#!/usr/bin/env python3
"""Export the pinned Qwen4 C128 token, n-gram and rotary input assets."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

CHECKPOINT_REVISION = "bc7fad8d9ce46b2229d8031506c2d3c3950fb810"
SHARDS = {
    "model-00001-of-00005.safetensors": (
        "105d17279011a08d4a428f14aa19255d10d3278db5bd890726ab6a52b2d353f9"
    ),
    "model-00005-of-00005.safetensors": (
        "f19fcd57648aa7b55a848348d8f541ef2e4512e2e7c76d19799da0540f77bcc1"
    ),
}
NGRAM_PREFIX = "model.layers.1.ple.ple_embedding."
CAPACITY = 128


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export_bf16(shard, key: str, shape: tuple[int, int], path: Path) -> None:
    rows = shard.get_slice(key)
    if tuple(rows.get_shape()) != shape or rows.get_dtype() != "BF16":
        raise ValueError(f"Unexpected shape or dtype for {key}")
    with path.open("xb") as output:
        for row in range(0, shape[0], 16384):
            batch = rows[row : row + 16384]
            batch.view(torch.uint16).numpy().astype("<u2", copy=False).tofile(output)


def export_inputs(checkpoint: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    with tempfile.TemporaryDirectory(prefix="qwen4-input-assets-", dir=output.parent) as staging:
        root = Path(staging)
        for filename, expected in SHARDS.items():
            if sha256(checkpoint / filename) != expected:
                raise ValueError(f"Checkpoint digest mismatch for {filename}")
        first, last = (checkpoint / filename for filename in SHARDS)
        with safe_open(first, framework="pt", device="cpu") as shard:
            fields = {
                "multipliers": "layer_multipliers",
                "sizes": "ngram_heads_vocab_sizes",
                "offsets": "ngram_heads_offsets",
            }
            for field, key in fields.items():
                values = shard.get_tensor(NGRAM_PREFIX + key).flatten().tolist()
                (root / f"ngram-{field}.txt").write_text(" ".join(map(str, values)) + "\n")
            export_bf16(
                shard,
                NGRAM_PREFIX + "ngram_embedding.shard_0.weight",
                (1185792, 128),
                root / "ngram-embedding.bf16",
            )
        with safe_open(last, framework="pt", device="cpu") as shard:
            export_bf16(
                shard, "model.embed_tokens.weight", (248320, 2048), root / "token-embedding.bf16"
            )

        rotary = Qwen4MoeTextRotaryEmbedding(config)
        positions = torch.arange(CAPACITY)[None, None]
        cos, sin = rotary(torch.empty(1, CAPACITY, config.hidden_size), positions)
        for name, values in (("cos", cos), ("sin", sin)):
            if values.shape != (1, CAPACITY, 64):
                raise ValueError(f"Unexpected rotary {name} shape {values.shape}")
            np.asarray(values.detach().numpy(), dtype="<f2").tofile(root / f"rotary-{name}.f16")

        report = {
            "checkpoint_revision": CHECKPOINT_REVISION,
            "checkpoint_shards": SHARDS,
            "capacity": CAPACITY,
            "assets": {
                path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
                for path in sorted(root.iterdir())
            },
        }
        (root / "assets.json").write_text(json.dumps(report, indent=2) + "\n")
        root.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_inputs(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
