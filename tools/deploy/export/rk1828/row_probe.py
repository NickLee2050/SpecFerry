"""Compile a row profile. Qwen3.5 attention supports longer KV histories."""

from pathlib import Path

import torch

from .dense import Checkpoint, export_delta, export_step, pack_experts
from .gemma4.rows import prepare_attention


@torch.no_grad()
def export(
    source,
    index,
    rows,
    precision,
    target,
    capacity=512,
    grouping="separate",
    *,
    repeat_current_kv=False,
):
    cfg = source.config
    graph = source.graph(
        "probe",
        index,
        rows,
        capacity,
        precision,
        grouping=grouping,
        repeat_current_kv=repeat_current_kv,
    )
    layer = source.layer(index)
    metadata = dict(
        layer=index, rows=rows, precision=precision, capacity=capacity, model=cfg.model_type
    )
    target.mkdir()
    if hasattr(layer, "linear_attn"):
        metadata["projection_grouping"] = graph["grouping"]
        export_delta(layer, torch.zeros(1, rows, cfg.hidden_size), graph, target, 1, precision)
    else:
        if source.gemma:
            error = pack_experts(source, layer, grouped=rows != 1)
            if rows != 1:
                metadata["expert_group_size"] = layer.experts.group_size
            metadata["expert_relative_l2"] = error
        if graph["repeat"]:
            metadata["repeat_current_kv"] = True
        module, ports = prepare_attention(source, layer, index, rows, graph)
        metadata.update(inputs={k: list(v.shape) for k, v in ports.items()})
        export_step(target / "attention", module, ports, graph["outputs"], 1, precision)
    return metadata


def execute(args):
    return export(
        Checkpoint(Path(args.checkpoint)),
        args.layer,
        args.rows,
        args.precision,
        Path(args.output),
        args.capacity,
        args.projection_grouping,
        repeat_current_kv=args.repeat_current_kv,
    )
