"""Compile standalone C512 row profiles. The checkpoint fixes the model and routing."""

import argparse
import json
from pathlib import Path

import torch

from .dense import (
    AttentionStep,
    Checkpoint,
    DeltaOutput,
    DeltaProjection,
    delta_weights,
    export_step,
)
from .gemma4.moe import GroupedExperts, PackedExperts
from .gemma4.rows import PackedAttention, causal_mask, pack_inputs


@torch.no_grad()
def export(source, index, rows, precision, target):
    cfg = source.config
    layer = source.layer(index)
    metadata = dict(layer=index, rows=rows, precision=precision, capacity=512, model=cfg.model_type)
    target.mkdir()
    hidden = torch.zeros(1, rows, cfg.hidden_size)
    if hasattr(layer, "linear_attn"):
        delta_weights(layer).numpy().tofile(target / "delta.f32")
        export_step(
            target / "projection",
            DeltaProjection(layer),
            dict(hidden=hidden),
            ("projection",),
            1,
            precision,
        )
        mixed = torch.zeros(1, rows, layer.linear_attn.out_proj.in_features)
        export_step(
            target / "output",
            DeltaOutput(layer),
            dict(hidden=hidden, mixed=mixed),
            ("result",),
            1,
            precision,
        )
    else:
        if source.gemma:
            if not cfg.enable_moe_block or index not in (0, 5):
                raise ValueError("Expected a local or global Gemma MoE producer")
            if rows == 1:
                packed = PackedExperts(layer.experts)
            else:
                packed = GroupedExperts(layer.experts)
                metadata["expert_group_size"] = packed.group_size
            sample = source.tensor("embed_tokens.weight", [2, 106, 1000, 12000])
            _, weights, selected = layer.router(sample)
            values = layer.pre_feedforward_layernorm_2(sample)
            ref = layer.experts(values, selected, weights)
            error = (packed(values, selected, weights) - ref).norm() / ref.norm()
            if not error < 1e-5:
                raise ValueError(f"Expert mismatch: {error}")
            metadata.update(expert_relative_l2=error.item())
            layer.experts = packed
        step = AttentionStep(layer)
        if step.shared:
            raise ValueError("Only KV producers are supported")
        heads = cfg.num_attention_heads // layer.self_attn.num_key_value_groups
        cos, sin = source.rotary(index, torch.arange(rows).unsqueeze(0))
        cache = torch.zeros(1, heads, 512 - rows, layer.self_attn.head_dim)
        mask = causal_mask(rows, 0, False, 512)
        ple = getattr(cfg, "hidden_size_per_layer_input", 0) if source.gemma else 0
        features = torch.zeros(1, rows, ple) if ple else None
        module = PackedAttention(
            step, cos.size(-1), hidden=cfg.hidden_size, heads=heads, ple=ple, capacity=512
        )
        ports = pack_inputs(hidden, cos, sin, cache, cache.clone(), mask, features)
        metadata.update(inputs={k: list(v.shape) for k, v in ports.items()})
        export_step(target / "attention", module, ports, ("result",), 1, precision)
    (target / "profile.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("rows", type=int, choices=(1, 8, 16, 64, 128))
    parser.add_argument("precision", choices=("w4a16", "w6a16", "w8a16"))
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(Checkpoint(args.checkpoint, None), args.layer, args.rows, args.precision, args.target)


if __name__ == "__main__":
    main()
