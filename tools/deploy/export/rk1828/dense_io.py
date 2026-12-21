"""Export the Gemma per-layer inputs and vocabulary slices for dense RK1828 decoders."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

from .dense import Checkpoint, PerLayerInputs, export_step


def export_tables(source, target, capacity):
    """Stream embedding files without expanding the multi-GiB Gemma table to FP32."""
    if source.fixture:
        raise ValueError("Input tables require a full checkpoint")
    cfg = source.config
    target.mkdir()
    tables = {"embed_tokens": cfg.hidden_size}
    if source.gemma and cfg.hidden_size_per_layer_input:
        tables["embed_tokens_per_layer"] = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input
    for name, width in tables.items():
        key, path = source.table(name)
        with safe_open(path, framework="pt") as reader:
            table = reader.get_tensor(key)
            if table.shape != (cfg.vocab_size, width) or table.dtype != torch.bfloat16:
                raise ValueError(f"Unexpected BF16 table {key}")
            table.view(torch.int16).numpy().tofile(target / f"{name}.bf16")
    positions = torch.arange(capacity)[None]
    for kind in sorted(set(cfg.layer_types) - {"linear_attention"}):
        if kind not in ("full_attention", "sliding_attention"):
            raise ValueError(f"Unexpected attention type {kind}")
        cos, sin = source.rotary(cfg.layer_types.index(kind), positions)
        torch.stack((cos, sin), dim=2).half().numpy().tofile(target / f"{kind}.f16")
    return dict(capacity=capacity, tables=tables, vocabulary=cfg.vocab_size)


class VocabularySlice(nn.Module):
    """Split contiguous ranges to bound ONNX size and per-core weight residency."""

    def __init__(self, source, index, slices=4):
        super().__init__()
        cfg = source.config
        if slices not in (4, 8) or cfg.vocab_size % slices or not 0 <= index < slices:
            raise ValueError("Invalid vocabulary split")
        width = cfg.vocab_size // slices
        self.start = index * width
        self.stop = self.start + width
        name = "embed_tokens.weight" if source.gemma else "lm_head.weight"
        weights = source.tensor(name, slice(self.start, self.stop))
        if weights.shape != (width, cfg.hidden_size):
            raise ValueError("Incomplete vocabulary rows")
        self.register_buffer("weights", weights)
        norm = Gemma4RMSNorm if source.gemma else Qwen3_5RMSNorm
        if cfg.model_type == "gemma4_unified_text":
            from transformers.models.gemma4_unified.modeling_gemma4_unified import (
                Gemma4UnifiedRMSNorm,
            )

            norm = Gemma4UnifiedRMSNorm
        self.norm = norm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm.load_state_dict({"weight": source.tensor("norm.weight")})
        self.cap = getattr(cfg, "final_logit_softcapping", None)

    def forward(self, hidden):
        scores = nn.functional.linear(self.norm(hidden), self.weights)
        if self.cap:
            scores = torch.tanh(scores / self.cap) * self.cap
        return scores


class PerLayerRows(PerLayerInputs):
    """Return per-token layer inputs as a flat feature vector for the multi-row adapter."""

    def forward(self, hidden, table):
        return super().forward(hidden, table).flatten(2)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("part", choices=("tables", "ple", *(f"head{i}" for i in range(8))))
    parser.add_argument("--head-slices", type=int, choices=(4, 8), default=4)
    parser.add_argument("--capacity", type=int, choices=(128, 512, 1024, 2048), default=128)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixture", type=Path, help="Offline test only")
    parser.add_argument("--precision", choices=("w4a16", "w6a16", "w8a16"))
    parser.add_argument("--cores", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--rows", type=int, choices=(1, 16, 48, 64, 128), default=1)
    args = parser.parse_args()
    if args.rows != 1 and args.part != "ple":
        parser.error("Multiple rows require the Gemma4-E4B per-layer input graph")
    source = Checkpoint(args.checkpoint, args.fixture)
    cfg = source.config
    if args.part == "tables":
        info = export_tables(source, args.output, args.capacity)
        (args.output / "tables.json").write_text(json.dumps(info, indent=2) + "\n")
        return
    info = dict(
        model=cfg.model_type,
        part=args.part,
        hidden_size=cfg.hidden_size,
        num_experts=getattr(cfg, "num_experts", None),
        fixture=bool(args.fixture),
        precision=args.precision,
        cores=args.cores,
    )
    inputs = dict(hidden=torch.zeros(1, args.rows, cfg.hidden_size))
    if args.part == "ple":
        if not source.gemma or not cfg.hidden_size_per_layer_input:
            parser.error("Only Gemma4-E4B uses the per-layer input graph")
        inputs["table"] = torch.zeros(
            1, args.rows, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input
        )
        info["rows"] = args.rows
        module = PerLayerInputs(source) if args.rows == 1 else PerLayerRows(source)
        outputs = ("ple",)
    else:
        module = VocabularySlice(source, int(args.part[-1]), args.head_slices)
        info.update(start=module.start, stop=module.stop)
        outputs = ("logits",)
    export_step(args.output, module, inputs, outputs, args.cores, args.precision)
    (args.output / "part.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
