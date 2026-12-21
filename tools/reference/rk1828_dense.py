"""Replay a dense text decoder subset with SpecFerry's static ports and host state.

Run with python -m tools.reference.rk1828_dense. Supply a shared object built
from delta_m1.cpp and delta_m1_c_api.cpp for Qwen3.5-9B. This checks FP32
before conversion, not RKNN3 quantization or board performance.
"""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

from tools.deploy.export.rk1828.dense import (
    AttentionStep,
    Checkpoint,
    DeltaOutput,
    DeltaProjection,
    PerLayerInputs,
    cache_owner,
    delta_weights,
)


class DeltaState:
    def __init__(self, library, layer):
        self.lib = ct.CDLL(str(library.resolve()))
        self.handle = ct.c_void_p()
        self.error = ct.create_string_buffer(512)
        weights = delta_weights(layer)
        self.call("specferry_qwen35_9b_delta_open", weights, ct.byref(self.handle))

    def call(self, name, *args):
        values = []
        for value in args:
            if isinstance(value, torch.Tensor):
                if value.dtype != torch.float32 or not value.is_contiguous() or value.is_cuda:
                    raise ValueError("Expected contiguous FP32 on CPU")
                values.extend((ct.c_void_p(value.data_ptr()), ct.c_size_t(value.numel())))
            else:
                values.append(value)
        if getattr(self.lib, name)(*values, self.error):
            raise RuntimeError(self.error.value.decode())

    def advance(self, projection):
        output = torch.empty(1, 1, 4096)
        self.call("specferry_qwen4_delta_advance", self.handle, projection, output)
        return output

    def snapshot(self):
        conv = torch.empty(1, 8192, 4)
        state = torch.empty(1, 32, 128, 128)
        self.call("specferry_qwen4_delta_snapshot", self.handle, conv, state)
        return conv, state

    def close(self):
        self.lib.specferry_qwen4_delta_close.restype = None
        self.lib.specferry_qwen4_delta_close(self.handle)


def check(name, actual, expected):
    if actual.shape != expected.shape or not torch.isfinite(actual).all():
        raise ValueError(
            f"Invalid {name} shape or values: {actual.shape}, expected {expected.shape}"
        )
    delta = actual - expected
    relative = delta.norm() / expected.norm().clamp_min(1e-8)
    peak = delta.abs().max()
    if not torch.isfinite(relative) or (relative > 1e-4 and peak > 1e-5):
        raise ValueError(f"{name} relative L2 {relative.item():g}, max abs {peak.item():g}")
    return {"relative_l2": relative.item(), "max_abs": peak.item()}


def inputs(source, rows):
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
    check("per-layer inputs", ple, model.project_per_layer_inputs(hidden, token_ple))
    return hidden, ple


def replay_delta(layer, hidden, cache, library):
    projection = DeltaProjection(layer)
    output = DeltaOutput(layer)
    state = DeltaState(library, layer)
    try:
        rows = [output(x, state.advance(projection(x))) for x in hidden.split(1, dim=1)]
        conv, recurrent = state.snapshot()
        checks = dict(
            convolution=check("convolution", conv, cache.conv_states[0]),
            recurrence=check("recurrence", recurrent, cache.recurrent_states[0]),
        )
        return torch.cat(rows, dim=1), checks
    finally:
        state.close()


def replay_attention(layer, index, hidden, rotary, ple, capacity, banks, cache):
    cfg = layer.self_attn.config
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
    checks = {}
    if not step.shared:
        for name, bank, ref in zip(
            ("key", "value"), banks[index], (cache.keys, cache.values), strict=True
        ):
            checks[name] = check(name, bank[:, :, : hidden.shape[1]], ref)
    return torch.cat(rows, dim=1), checks


@torch.no_grad()
def replay(source_for, layers, rows, capacity, library):
    source = source_for(0)
    cfg = source.config
    hidden, ple = inputs(source, rows)
    baseline = hidden
    cache = DynamicCache(config=cfg)
    banks, shared = {}, {}
    positions = torch.arange(len(rows))[None]
    mask = torch.zeros(1, 1, len(rows), len(rows)).masked_fill(positions > positions.T, -10000)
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
            hidden, checks = replay_delta(layer, hidden, cache.layers[index], library)
        else:
            hidden, checks = replay_attention(
                layer,
                index,
                hidden,
                rotary,
                per_layer,
                capacity,
                banks,
                None if cache_owner(cfg, index) != index else cache.layers[index],
            )
        checks["hidden"] = check(f"layer {index}", hidden, baseline)
        print(json.dumps(dict(layer=index, tokens=len(rows), **checks)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument(
        "--fixtures",
        type=Path,
        help="Prefix of <prefix>-<layer>.safetensors with embedding rows in prompt order",
    )
    parser.add_argument("--delta-library", type=Path)
    parser.add_argument("--capacity", type=int, choices=(128, 512), default=128)
    args = parser.parse_args()
    ids = [int(token) for token in args.ids.read_text().split()]
    if not 2 <= len(ids) < args.capacity or sorted(set(args.layers)) != args.layers:
        parser.error("Expected 2 to capacity-1 tokens and strictly increasing layers")

    def source_for(i):
        return Checkpoint(
            args.checkpoint, Path(f"{args.fixtures}-{i}.safetensors") if args.fixtures else None
        )

    if not source_for(0).gemma and not args.delta_library:
        parser.error("Qwen requires --delta-library")
    replay(
        source_for,
        args.layers,
        list(range(len(ids))) if args.fixtures else ids,
        args.capacity,
        args.delta_library,
    )


if __name__ == "__main__":
    main()
