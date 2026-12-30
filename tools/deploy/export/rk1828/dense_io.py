"""Export the Gemma per-layer inputs and vocabulary slices for dense RK1828 decoders."""

from pathlib import Path

import torch
from torch import nn
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

from .common.planner import plan
from .dense import Checkpoint, PerLayerInputs, export_step


def export_tables(source, target, capacity):
    """Stream embedding files without expanding the multi-GiB Gemma table to FP32."""
    if source.fixture:
        raise ValueError("Input tables require a full checkpoint")
    cfg = source.config
    target.mkdir()
    tables = source.profile["tables"]
    for name, width in tables.items():
        key, path = source.table(name)
        plan(
            "export",
            action="table",
            source=str(path.resolve()),
            key=key,
            shape=[cfg.vocab_size, width],
            output=str((target / f"{name}.bf16").absolute()),
        )
    positions = torch.arange(capacity)[None]
    for kind, index in source.profile["rotary"].items():
        cos, sin = source.rotary(index, positions)
        torch.stack((cos, sin), dim=2).half().numpy().tofile(target / f"{kind}.f16")
    return dict(capacity=capacity, tables=tables, vocabulary=cfg.vocab_size)


class VocabularySlice(nn.Module):
    """Split contiguous ranges to bound ONNX size and per-core weight residency."""

    def __init__(self, source, index, slices=4):
        super().__init__()
        cfg = source.config
        ranges = source.profile["slices"].get(str(slices), [])
        if not 0 <= index < len(ranges):
            raise ValueError("Invalid vocabulary split")
        self.start, self.stop = ranges[index]
        weights = source.tensor(source.profile["head"], slice(self.start, self.stop))
        if weights.shape != (self.stop - self.start, cfg.hidden_size):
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
def execute(args):
    args.output = Path(args.output)
    source = Checkpoint(Path(args.checkpoint), Path(args.fixture) if args.fixture else None)
    cfg = source.config
    if args.part == "tables":
        return export_tables(source, args.output, args.capacity)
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
        width = source.profile["tables"].get("embed_tokens_per_layer")
        if not width:
            raise ValueError("Only Gemma4-E4B uses the per-layer input graph")
        inputs["table"] = torch.zeros(1, args.rows, width)
        info["rows"] = args.rows
        module = PerLayerInputs(source) if args.rows == 1 else PerLayerRows(source)
        outputs = ("ple",)
    else:
        module = VocabularySlice(source, int(args.part[-1]), args.head_slices)
        info.update(start=module.start, stop=module.stop)
        outputs = ("logits",)
    export_step(args.output, module, inputs, outputs, args.cores, args.precision)
    return info
