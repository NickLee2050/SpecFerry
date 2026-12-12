#!/usr/bin/env python3
"""Assemble a four-card Qwen4 C128 general-graph package on the conversion host."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

LAYERS = 40
CHECKPOINT_REVISION = "bc7fad8d9ce46b2229d8031506c2d3c3950fb810"
DEVICES = ("0000:01:00.0", "0001:11:00.0", "0002:21:00.0", "0003:31:00.0")


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def stage_graph(source: Path, target: Path) -> int:
    target.mkdir(parents=True)
    for name in ("model.rknn", "model.weight"):
        os.link(source / name, target / name)
    weight_bytes = (target / "model.weight").stat().st_size
    if not 0 < weight_bytes <= 1 << 30:
        raise ValueError(f"Graph payload outside the RK1828 runtime range in {source}")
    return weight_bytes


def stage_layers(
    converted: Path, package: Path, precision: str, devices: tuple[str, ...]
) -> tuple[list[list[str]], list[int]]:
    deltas = converted / "delta-two-graph"
    full_attention = converted / "attention-composition" / "compiled"
    rows = []
    card_sizes = [0] * len(devices)
    for layer in range(LAYERS):
        placement = layer // (LAYERS // len(devices))
        name = f"layer-{layer:02d}"
        pre = f"{name}/pre"
        post = f"{name}/post"
        if layer % 4 == 3:
            source = full_attention / name
            if (
                not (source / "artifacts.json").is_file()
                or not (source / "completed-weight-audit.json").is_file()
            ):
                raise FileNotFoundError(f"Missing accepted attention conversion for {name}")
            core = f"{name}/core"
            card_sizes[placement] += stage_graph(source / "w16a16" / "pre", package / pre)
            card_sizes[placement] += stage_graph(source / precision / "core", package / core)
            card_sizes[placement] += stage_graph(source / precision / "post", package / post)
            rows.append(["attention", devices[placement], pre, core, post])
        else:
            source = deltas / name
            report = json.loads((source / "compiled.json").read_text())
            if report["layer"] != layer or report["verified_checkpoint"] is not True:
                raise ValueError(f"DeltaNet source verification is incomplete for {name}")
            host = f"{name}/host-delta.f32"
            card_sizes[placement] += stage_graph(source / precision / "pre", package / pre)
            card_sizes[placement] += stage_graph(source / precision / "post", package / post)
            os.link(source / "host-delta.f32", package / host)
            rows.append(["delta", devices[placement], pre, post, host])
    return rows, card_sizes


def stage_endpoints(converted: Path, package: Path) -> tuple[int, int]:
    ple = converted / "reference" / "reference-ple-layer1-host-fallback"
    tail = converted / "reference" / "reference-ple-layer1-split-typed" / "tail"
    ple_bytes = stage_graph(ple / "projections", package / "ple/projections")
    ple_bytes += stage_graph(tail, package / "ple/tail")
    with (package / "ple/scales.f32").open("xb") as scales:
        for part in ("key", "query", "conv"):
            raw = (ple / "export" / f"norm_{part}_scale.f32").read_bytes()
            if len(raw) != 8192 * 4:
                raise ValueError(f"Invalid Qwen4 PLE scale buffer for {part}")
            scales.write(raw)
    output = converted / "qwen4-output"
    output_bytes = stage_graph(output / "diagnosis/mixer-manual", package / "output/mixer")
    output_bytes += stage_graph(output / "head", package / "output/head")
    return ple_bytes, output_bytes


def stage_inputs(source: Path, target: Path) -> None:
    target.mkdir()
    metadata = json.loads((source / "assets.json").read_text())
    if metadata["checkpoint_revision"] != CHECKPOINT_REVISION:
        raise ValueError("Unexpected Qwen4 input asset checkpoint revision")
    os.link(source / "assets.json", target / "assets.json")
    for name in (
        "token-embedding.bf16",
        "ngram-embedding.bf16",
        "ngram-multipliers.txt",
        "ngram-sizes.txt",
        "ngram-offsets.txt",
        "rotary-cos.f16",
        "rotary-sin.f16",
    ):
        expected = metadata["assets"][name]
        path = source / name
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise ValueError(f"Input asset checksum mismatch for {name}")
        os.link(path, target / name)


def assemble(converted: Path, output: Path, precision: str, devices: tuple[str, ...]) -> None:
    if len(devices) != 4 or len(set(devices)) != 4 or any(not device for device in devices):
        raise ValueError("Supply four distinct RK1828 device IDs")
    if output.exists():
        raise FileExistsError(output)
    if not (converted / "reference/checkpoint/.verified").is_file():
        raise FileNotFoundError("The five-shard checkpoint verification record is missing")

    with tempfile.TemporaryDirectory(prefix="qwen4-package-", dir=output.parent) as staging:
        package = Path(staging)
        rows, card_sizes = stage_layers(converted, package, precision.lower(), devices)
        ple_bytes, output_bytes = stage_endpoints(converted, package)
        card_sizes[0] += ple_bytes
        card_sizes[-1] += output_bytes
        stage_inputs(converted / "input-assets", package / "input-assets")
        rows.insert(0, ["specferry-qwen4-c128-v1", precision])
        rows.extend(
            [
                ["ple", "ple/projections", "ple/tail", "ple/scales.f32"],
                ["output", "output/mixer", "output/head"],
            ]
        )
        (package / "package.tsv").write_text("\n".join("\t".join(row) for row in rows) + "\n")
        metadata = {
            "checkpoint_revision": CHECKPOINT_REVISION,
            "rknn3_toolkit_version": "1.2.0",
            "rknn3_runtime_version_tested_in_controls": "1.2.0",
            "decoder_precision": precision,
            "head_precision": "W6A16",
            "capacity": 128,
            "device_weight_bytes": dict(zip(devices, card_sizes, strict=True)),
        }
        (package / "package.json").write_text(json.dumps(metadata, indent=2) + "\n")
        files = sorted(path for path in package.rglob("*") if path.is_file())
        (package / "SHA256SUMS").write_text(
            "".join(f"{digest(path)}  {path.relative_to(package)}\n" for path in files)
        )
        package.rename(output)
    print(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("converted", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("precision", choices=("W8A16", "W4A16"))
    parser.add_argument("--devices", nargs=4, default=DEVICES)
    args = parser.parse_args()
    assemble(args.converted, args.output, args.precision, tuple(args.devices))


if __name__ == "__main__":
    main()
