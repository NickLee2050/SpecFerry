"""Replay a dense text decoder subset with SpecFerry's static ports and host state.

Use one SDK-free Rust replay process per model. This checks FP32
before conversion, not RKNN3 quantization or board performance.
"""

import json
import subprocess
import sys
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

from tools.deploy.export.rk1828.common.planner import plan
from tools.deploy.export.rk1828.dense import (
    AttentionStep,
    Checkpoint,
    DeltaOutput,
    DeltaProjection,
    PerLayerInputs,
    cache_owner,
    delta_weights,
)


def tensor(worker, value):
    if value.dtype != torch.float32 or value.device.type != "cpu":
        raise ValueError("Expected CPU FP32 tensor")
    worker.stdin.write((" ".join(map(str, value.shape)) + "\n").encode())
    worker.stdin.write(memoryview(value.contiguous().numpy()).cast("B"))


def inputs(source, rows, worker):
    hidden = source.tensor("embed_tokens.weight", rows)[None]
    if not source.gemma:
        return hidden, None
    cfg = source.config
    hidden = hidden * cfg.hidden_size**0.5
    if not cfg.hidden_size_per_layer_input:
        return hidden, None
    table = source.tensor("embed_tokens_per_layer.weight", rows)[None]
    ple = PerLayerInputs(source)(hidden, table)
    with torch.device("meta"):
        model = Gemma4TextModel(cfg)
    for name in ("per_layer_model_projection", "per_layer_projection_norm"):
        getattr(model, name).load_state_dict(
            {"weight": source.tensor(name + ".weight")}, assign=True
        )
    token_ple = (
        table.view(1, len(rows), cfg.num_hidden_layers, -1) * cfg.hidden_size_per_layer_input**0.5
    )
    worker.stdin.write(b"ple\n")
    tensor(worker, ple)
    tensor(worker, model.project_per_layer_inputs(hidden, token_ple))
    return hidden, ple


def replay_delta(layer, hidden, cache, worker):
    projection = DeltaProjection(layer)
    output = DeltaOutput(layer)
    rows = hidden.split(1, dim=1)
    worker.stdin.write(b"delta\n")
    tensor(worker, delta_weights(layer))
    for x in rows:
        tensor(worker, projection(x))
    tensor(worker, cache.conv_states[0])
    tensor(worker, cache.recurrent_states[0])
    worker.stdin.flush()
    mixed = torch.empty(1, len(rows), 4096, dtype=torch.float32)
    if worker.stdout.readinto(memoryview(mixed.numpy()).cast("B")) != mixed.nbytes:
        raise ValueError("Incomplete DeltaNet output")
    blocks = mixed.split(1, dim=1)
    return torch.cat([output(x, y) for x, y in zip(rows, blocks, strict=True)], dim=1)


def replay_attention(layer, index, hidden, rotary, ple, capacity, banks, cache, owner, worker):
    cfg = layer.self_attn.config
    if owner is None:
        owner = cache_owner(cfg, index)
    step = AttentionStep(layer)
    if step.shared and owner not in banks:
        raise ValueError(f"Layer {index} needs the history of layer {owner}")
    if not step.shared:
        heads = cfg.num_attention_heads // layer.self_attn.num_key_value_groups
        shape = (1, heads, capacity, layer.self_attn.head_dim)
        banks[index] = torch.zeros(shape), torch.zeros(shape)
    rows = []
    for pos, x in enumerate(hidden.split(1, dim=1)):
        # Producers append in the scratch slot. Shared layers read the completed prefix.
        count = pos + int(step.shared)
        slots = capacity if step.shared else capacity - 1
        key, value = (t[:, :, :slots] for t in banks[owner])
        mask = torch.full((1, 1, 1, capacity), -10000.0)
        mask[..., :count] = 0
        if not step.shared:
            mask[..., -1] = 0
        cos, sin = (t[:, pos : pos + 1] for t in rotary)
        result = step(x, cos, sin, key, value, mask, None if ple is None else ple[:, pos : pos + 1])
        if step.shared:
            rows.append(result)
        else:
            rows.append(result[0])
            for bank, row in zip(banks[index], result[1:], strict=True):
                bank[:, :, pos : pos + 1].copy_(row)
    worker.stdin.write(b"shared\n" if step.shared else b"kv\n")
    if not step.shared:
        for bank, ref in zip(banks[index], (cache.keys, cache.values), strict=True):
            tensor(worker, bank[:, :, : hidden.shape[1]])
            tensor(worker, ref)
    return torch.cat(rows, dim=1)


@torch.no_grad()
def replay(source_for, layers, rows, capacity, worker):
    source = source_for(0)
    cfg = source.config
    hidden, ple = inputs(source, rows, worker)
    baseline = hidden
    cache = DynamicCache(config=cfg)
    banks, shared = {}, {}
    positions = torch.arange(len(rows))[None]
    mask = torch.zeros(1, 1, len(rows), len(rows)).masked_fill(positions > positions.T, -10000)
    reports = []
    for index in layers:
        checkpoint = source_for(index)
        layer = checkpoint.layer(index)
        rotary = source.rotary(index, positions)
        per_layer = None if ple is None else ple[:, :, index]
        extra = dict(shared_kv_states=shared) if source.gemma else {}
        if per_layer is not None:
            extra["per_layer_input"] = per_layer
        delta = hasattr(layer, "linear_attn")
        baseline = layer(
            baseline,
            position_embeddings=rotary,
            past_key_values=cache,
            attention_mask=None if delta else mask,
            **extra,
        )
        if source.gemma and cfg.enable_moe_block:
            from tools.deploy.export.rk1828.gemma4.moe import PackedExperts

            layer.experts = PackedExperts(layer.experts)
        if delta:
            hidden = replay_delta(layer, hidden, cache.layers[index], worker)
        else:
            owner = source.profile["layers"][index]["owner"]
            hidden = replay_attention(
                layer,
                index,
                hidden,
                rotary,
                per_layer,
                capacity,
                banks,
                None if owner != index else cache.layers[index],
                owner,
                worker,
            )
        tensor(worker, hidden)
        tensor(worker, baseline)
        worker.stdin.flush()
        report = worker.stdout.readline()
        if not report.endswith(b"\n"):
            raise ValueError(f"Missing reference report at layer {index}")
        reports.append(json.loads(report))
    return reports


def execute(args):

    def fixture(i):
        return Path(f"{args.fixtures}-{i}.safetensors") if args.fixtures else None

    source = Checkpoint(Path(args.checkpoint), fixture(0))

    def source_for(i):
        if not args.fixtures or i == 0:
            return source
        return Checkpoint(Path(args.checkpoint), fixture(i))

    if sys.byteorder != "little":
        raise ValueError("Replay requires little-endian FP32 data")
    rows = plan(
        "reference",
        action="dense",
        ids=args.ids,
        layers=args.layers,
        fixtures=args.fixtures is not None,
        capacity=args.capacity,
        vocabulary=source.config.vocab_size,
        owners=[layer["owner"] for layer in source.profile["layers"]],
    )
    runner = args.runner or (
        Path(__file__).resolve().parents[2]
        / "build/intermediate/cargo/release/specferry_rk1828_dense_reference"
    )
    command = [runner, str(len(rows)), *map(str, args.layers)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        reports = replay(source_for, args.layers, rows, args.capacity, worker)
    if worker.returncode:
        raise subprocess.CalledProcessError(worker.returncode, command)
    return reports
