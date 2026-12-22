#!/usr/bin/env python3
"""Export the pinned Qwen4 token, n-gram and context-specific rotary input assets."""

import argparse
import json
import tempfile
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig

if __package__:
    from .common.artifacts import digest
    from .qwen4.layout import (
        DEFAULT_CAPACITY,
        EXPORT_CAPACITIES,
        HIDDEN,
        INPUT_ASSETS,
        ROTARY_WIDTH,
        checkpoint_revision,
    )
else:
    from common.artifacts import digest
    from qwen4.layout import (
        DEFAULT_CAPACITY,
        EXPORT_CAPACITIES,
        HIDDEN,
        INPUT_ASSETS,
        ROTARY_WIDTH,
        checkpoint_revision,
    )


SHARDS = {
    "model-00001-of-00005.safetensors": (
        "105d17279011a08d4a428f14aa19255d10d3278db5bd890726ab6a52b2d353f9"
    ),
    "model-00005-of-00005.safetensors": (
        "f19fcd57648aa7b55a848348d8f541ef2e4512e2e7c76d19799da0540f77bcc1"
    ),
}
NGRAM_PREFIX = "model.layers.1.ple.ple_embedding."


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


def write_bf16(shard, key: str, shape: tuple[int, int], output: BinaryIO) -> None:
    rows = shard.get_slice(key)
    if tuple(rows.get_shape()) != shape or rows.get_dtype() != "BF16":
        raise ValueError(f"Unexpected shape or dtype for {key}")
    for row in range(0, shape[0], 16384):
        batch = rows[row : row + 16384]
        batch.view(torch.uint16).numpy().astype("<u2", copy=False).tofile(output)


def export_inputs(
    checkpoint: Path,
    output: Path,
    capacity: int = DEFAULT_CAPACITY,
    reuse_assets: Path | None = None,
) -> None:
    if output.exists():
        raise FileExistsError(output)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.hidden_size != HIDDEN or capacity not in EXPORT_CAPACITIES:
        raise ValueError("Unexpected Qwen4 embedding width or context capacity")
    revision = checkpoint_revision(config)
    with tempfile.TemporaryDirectory(prefix="qwen4-input-assets-", dir=output.parent) as staging:
        root = Path(staging)
        if reuse_assets is None:
            assets = {}
            export_embeddings(checkpoint, root)
        else:
            previous = json.loads(reuse_assets.read_text())
            if (
                not (checkpoint / ".verified").is_file()
                or previous["checkpoint_revision"] != revision
                or previous["checkpoint_shards"] != SHARDS
                or set(previous["assets"]) != set(INPUT_ASSETS)
            ):
                raise ValueError("Incompatible verified Qwen4 input assets")
            assets = previous["assets"]
        export_rotary(config, root, capacity)
        for path in sorted(root.iterdir()):
            assets[path.name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
        report = {
            "checkpoint_revision": revision,
            "checkpoint_shards": SHARDS,
            "capacity": capacity,
            "assets": assets,
        }
        (root / "assets.json").write_text(json.dumps(report, indent=2) + "\n")
        root.rename(output)


def export_embeddings(checkpoint: Path, root: Path) -> None:
    for filename, expected in SHARDS.items():
        if digest(checkpoint / filename) != expected:
            raise ValueError(f"Checkpoint digest mismatch for {filename}")
    first, last = checkpoint / next(iter(SHARDS)), checkpoint / next(reversed(SHARDS))
    with safe_open(first, framework="pt", device="cpu") as shard:
        fields = {
            "multipliers": "layer_multipliers",
            "sizes": "ngram_heads_vocab_sizes",
            "offsets": "ngram_heads_offsets",
        }
        for field, key in fields.items():
            values = shard.get_tensor(NGRAM_PREFIX + key).flatten().tolist()
            (root / f"ngram-{field}.txt").write_text(" ".join(map(str, values)) + "\n")
        with (root / "ngram-embedding.bf16").open("xb") as output:
            key = NGRAM_PREFIX + "ngram_embedding.shard_0.weight"
            write_bf16(shard, key, (1185792, 128), output)
    with safe_open(last, framework="pt", device="cpu") as shard:
        with (root / "token-embedding.bf16").open("xb") as output:
            write_bf16(shard, "model.embed_tokens.weight", (248320, HIDDEN), output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, choices=EXPORT_CAPACITIES, default=DEFAULT_CAPACITY)
    parser.add_argument(
        "--reuse-assets",
        type=Path,
        help="Verified base assets.json. "
        "Emit only rotary files and updated metadata for qwen4.context",
    )
    args = parser.parse_args()
    export_inputs(args.checkpoint, args.output, args.capacity, args.reuse_assets)


if __name__ == "__main__":
    main()
