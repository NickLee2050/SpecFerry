"""Rebuild only the Qwen4 full-attention cores for a different static context capacity.

Run with the checkpoint's pinned Transformers source. Each layer exports once.
Each converted precision gets a dedicated directory. The residual and mixer
graphs do not depend on cache length and are reused by the package builder.
"""

import argparse
import json
from itertools import groupby
from pathlib import Path

import onnx
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention,
    Qwen4MoeTextRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)

from ..common.artifacts import GRAPH_FILES, digest
from ..common.compiler import compile_onnx, fp16_ports
from .layout import (
    ATTENTION_LAYERS,
    CHECKPOINT_REVISION,
    DECODER_PRECISIONS,
    EXPORT_CAPACITIES,
    HIDDEN,
    checkpoint_revision,
)

INPUTS = ("hidden", "cos", "sin", "past_k", "past_v", "mask")
OUTPUTS = ("attention", "present_k", "present_v")


class AttentionStep(nn.Module):
    """One dense attention step with the new KV row always in the final slot."""

    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def forward(self, hidden, cos, sin, past_k, past_v, mask):
        layer = self.attention
        width = layer.head_dim
        shape = (*hidden.shape[:-1], -1, width)
        packed = layer.q_proj(hidden).reshape(*hidden.shape[:-1], -1, 2 * width)
        query, gate = packed.chunk(2, dim=-1)
        query = layer.q_norm(query.reshape(shape)).transpose(1, 2)
        key = layer.k_norm(layer.k_proj(hidden).reshape(shape)).transpose(1, 2)
        value = layer.v_proj(hidden).reshape(shape).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        key_cache = torch.cat((past_k, key), dim=2)
        value_cache = torch.cat((past_v, value), dim=2)
        keys = repeat_kv(key_cache, layer.num_key_value_groups)
        values = repeat_kv(value_cache, layer.num_key_value_groups)
        scores = (query @ keys.transpose(2, 3)) * layer.scaling
        probabilities = torch.softmax(scores + mask, dim=-1, dtype=torch.float32).to(query.dtype)
        attended = (probabilities @ values).transpose(1, 2).reshape(*hidden.shape[:-1], -1)
        output = layer.o_proj(attended * torch.sigmoid(gate.reshape(attended.shape)))
        return output, key_cache, value_cache


def load_attention(checkpoint: Path, config, index: int, revision: str = CHECKPOINT_REVISION):
    """Read only this layer's tensors from the verified local sharded checkpoint."""
    record = checkpoint / ".verified"
    if not record.is_file():
        raise FileNotFoundError("Missing Qwen4 checkpoint verification record")
    if checkpoint_revision(config) != revision:
        raise ValueError("Checkpoint does not match the attention export target")
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    layer = Qwen4MoeTextAttention(config, index).eval()
    prefix = f"model.layers.{index}.self_attn."
    expected = layer.state_dict()
    tensors = {}
    entries = sorted((weight_map[prefix + name], name) for name in expected)
    for filename, group in groupby(entries, key=lambda item: item[0]):
        if Path(filename).name != filename:
            raise ValueError(f"Invalid attention shard name {filename}")
        with safe_open(checkpoint / filename, framework="pt", device="cpu") as shard:
            for _, name in group:
                value = shard.get_tensor(prefix + name)
                if value.dtype != torch.bfloat16 or value.shape != expected[name].shape:
                    raise ValueError(f"Invalid attention checkpoint tensor {prefix + name}")
                tensors[name] = value
    layer.load_state_dict(tensors, strict=True)
    return layer


def check_prefix(config, step, index: int, capacity: int, prefix: int):
    """Compare against the checkpoint's own indexed attention and all live KV entries."""
    layer = step.attention
    rotary = Qwen4MoeTextRotaryEmbedding(config)
    generator = torch.Generator().manual_seed(3617 + index)
    history = torch.randn(1, prefix, HIDDEN, generator=generator) * 0.12
    current = torch.randn(1, 1, HIDDEN, generator=generator) * 0.12
    cache = DynamicCache(config=config)
    mask = create_compression_mask(config, history, None, cache, layer_idx=index)
    layer(history, rotary(history, torch.arange(prefix)[None, None]), mask, cache)
    past = cache.layers[index]
    padding = capacity - 1 - prefix
    past_k = F.pad(past.keys, (0, 0, 0, padding))
    past_v = F.pad(past.values, (0, 0, 0, padding))
    mask = create_compression_mask(config, current, None, cache, layer_idx=index)
    cos, sin = rotary(current, torch.tensor([[[prefix]]]))
    truth, _ = layer(current, (cos, sin), mask, cache)
    dense_mask = torch.zeros(1, 1, 1, capacity)
    dense_mask[..., prefix:-1] = -10000.0
    inputs = current, cos, sin, past_k, past_v, dense_mask
    output, keys, values = step(*inputs)
    torch.testing.assert_close(output, truth, rtol=0, atol=2e-5)
    for actual, expected in ((keys, past.keys), (values, past.values)):
        active = torch.cat((actual[:, :, :prefix], actual[:, :, -1:]), dim=2)
        torch.testing.assert_close(active, expected, rtol=0, atol=0)
    return inputs, float((output - truth).abs().max())


@torch.no_grad()
def export_core(checkpoint: Path, dest: Path, index: int, capacity: int):
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    config._attn_implementation = "eager"
    if (
        index not in ATTENTION_LAYERS
        or config.layer_types[index] not in ("full_attention", "indexed_attention")
        or config.hidden_size != HIDDEN
        or config.num_key_value_heads != 2
        or config.head_dim != 256
        or capacity not in EXPORT_CAPACITIES
        or capacity > config.indexer_budget
    ):
        raise ValueError("Unsupported attention layer, geometry or indexer budget")
    revision = checkpoint_revision(config)
    step = AttentionStep(load_attention(checkpoint, config, index, revision)).eval()
    errors = {}
    for prefix in (96, capacity - 1):
        inputs, errors[prefix] = check_prefix(config, step, index, capacity, prefix)

    dest.mkdir()
    model = dest / "core.onnx"
    torch.onnx.export(
        step,
        inputs,
        str(model),
        opset_version=17,
        dynamo=False,
        input_names=list(INPUTS),
        output_names=list(OUTPUTS),
    )
    onnx.checker.check_model(str(model))
    metadata = {
        "checkpoint_revision": revision,
        "layer": index,
        "capacity": capacity,
        "max_abs_vs_reference_by_prefix": errors,
        "onnx_sha256": digest(model),
    }
    (dest / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return model


def convert_core(source: Path, precision: str):
    target = source.parent / precision.lower() / "core"
    target.mkdir(parents=True)
    compile_onnx(
        source,
        target,
        inputs=fp16_ports(INPUTS),
        outputs=fp16_ports(OUTPUTS),
        cores=1,
        precision=precision.lower(),
    )
    artifacts = {name: digest(target / name) for name in GRAPH_FILES}
    (target / "sha256.json").write_text(json.dumps(artifacts, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, choices=ATTENTION_LAYERS, required=True)
    parser.add_argument("--capacity", type=int, choices=EXPORT_CAPACITIES, required=True)
    parser.add_argument("--compile", nargs="+", choices=DECODER_PRECISIONS, default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / f"layer-{args.layer:02}"
    source = export_core(args.checkpoint, target, args.layer, args.capacity)
    for precision in args.compile:
        convert_core(source, precision)


if __name__ == "__main__":
    main()
