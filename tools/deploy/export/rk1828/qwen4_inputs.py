#!/usr/bin/env python3
"""Export the pinned Qwen4 token, n-gram and context-specific rotary input assets."""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig

from tools.deploy.export.rk1828.qwen4.layout import (
    EXPORT_CAPACITIES,
    HIDDEN,
    ROTARY_WIDTH,
    checkpoint_revision,
)


def export_rotary(config, output: Path, capacity: int) -> None:
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

    if capacity not in EXPORT_CAPACITIES or capacity > config.max_position_embeddings:
        raise ValueError(f"Unsupported Qwen4 rotary capacity {capacity}")
    rotary = Qwen4MoeTextRotaryEmbedding(config)
    positions = torch.arange(capacity)[None, None]
    cos, sin = rotary(torch.empty(1, capacity, config.hidden_size), positions)
    for name, values in (("cos", cos), ("sin", sin)):
        if values.shape != (1, capacity, ROTARY_WIDTH) or not torch.isfinite(values).all():
            raise ValueError(f"Invalid Qwen4 rotary {name} table {values.shape}")
        with (output / f"rotary-{name}.f16").open("xb") as stream:
            np.asarray(values.detach().numpy(), dtype="<f2").tofile(stream)


def execute(args):
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    if config.hidden_size != HIDDEN:
        raise ValueError("Unexpected Qwen4 embedding width")
    checkpoint_revision(config)
    export_rotary(config, Path(args.output), args.capacity)
