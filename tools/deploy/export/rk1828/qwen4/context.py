"""Stage a compact Qwen4 context upgrade from a verified C128 deployment.

The output contains the ten attention cores, rotary tables and updated metadata.
SHA256SUMS describes the complete destination package, including unchanged files.
Assemble into a fresh directory, never in place over hardlinks to the C128 package.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from ..common.artifacts import GRAPH_FILES, digest
from .layout import (
    ATTENTION_LAYERS,
    CHECKPOINT_REVISION,
    DEFAULT_CAPACITY,
    INPUT_ASSETS,
    LAYERS,
    PACKAGE_CAPACITIES,
    ROTARY_ASSETS,
    ROTARY_WIDTH,
    package_header,
)


def read_checksums(package: Path) -> dict[str, str]:
    checksums = {}
    for line in (package / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        if (
            len(checksum) != 64
            or any(ch not in "0123456789abcdef" for ch in checksum)
            or name in checksums
            or name == "."
            or str(Path(name)) != name
            or Path(name).is_absolute()
            or ".." in Path(name).parts
        ):
            raise ValueError(f"Invalid package checksum entry for {name}")
        checksums[name] = checksum
    for name in ("package.tsv", "package.json", "input-assets/assets.json"):
        if digest(package / name) != checksums.get(name):
            raise ValueError(f"Base package metadata changed for {name}")
    return checksums


def copy_verified(source: Path, root: Path, name: str, expected: str, checksums: dict[str, str]):
    """Copy a changed file, then verify the destination once for the deployment manifest."""
    target = root / name
    if name not in checksums:
        raise ValueError(f"Missing base package entry for {name}")
    shutil.copyfile(source, target)
    if digest(target) != expected:
        raise ValueError(f"Invalid replacement checksum for {name}")
    checksums[name] = expected


def stage_rotary(base: Path, inputs: Path, root: Path, capacity: int, checksums: dict[str, str]):
    target = root / "input-assets"
    metadata = json.loads((inputs / "assets.json").read_text())
    old = json.loads((base / "input-assets/assets.json").read_text())
    if (
        metadata["checkpoint_revision"] != CHECKPOINT_REVISION
        or metadata["capacity"] != capacity
        or metadata["checkpoint_shards"] != old["checkpoint_shards"]
        or set(metadata["assets"]) != set(INPUT_ASSETS)
    ):
        raise ValueError("Input assets do not match the expected Qwen4 checkpoint or capacity")
    for name, item in metadata["assets"].items():
        if name not in ROTARY_ASSETS:
            if item != old["assets"][name] or item["sha256"] != checksums.get(
                f"input-assets/{name}"
            ):
                raise ValueError(f"Unchanged asset {name} does not match the base package")
    target.mkdir()
    for name in ROTARY_ASSETS:
        expected = metadata["assets"][name]
        if (
            expected["bytes"] != capacity * ROTARY_WIDTH * 2
            or (inputs / name).stat().st_size != expected["bytes"]
        ):
            raise ValueError(f"Invalid rotary table size for {name}")
        copy_verified(inputs / name, root, f"input-assets/{name}", expected["sha256"], checksums)
    shutil.copyfile(inputs / "assets.json", target / "assets.json")


def stage_core(
    source: Path, root: Path, layer: int, precision: str, capacity: int, checksums: dict[str, str]
):
    metadata = json.loads((source / "manifest.json").read_text())
    if (
        metadata["layer"] != layer
        or metadata["checkpoint_revision"] != CHECKPOINT_REVISION
        or metadata["capacity"] != capacity
    ):
        raise ValueError(f"Incompatible attention core for layer {layer}")
    core = source / precision.lower() / "core"
    expected = json.loads((core / "sha256.json").read_text())
    target = f"layer-{layer:02}/core"
    (root / target).mkdir(parents=True)
    for name in GRAPH_FILES:
        if not 0 < (core / name).stat().st_size <= 1 << 30:
            raise ValueError(f"Invalid {name} for layer {layer}")
        copy_verified(core / name, root, f"{target}/{name}", expected[name], checksums)


def stage_upgrade(base: Path, cores: Path, inputs: Path, output: Path, capacity: int = 512):
    """Reuse the verified base package manifest for all context-independent artifacts."""
    if output.exists():
        raise FileExistsError(output)
    checksums = read_checksums(base)
    metadata = json.loads((base / "package.json").read_text())
    rows = (base / "package.tsv").read_text().splitlines()
    precision = metadata["decoder_precision"]
    if (
        metadata["checkpoint_revision"] != CHECKPOINT_REVISION
        or metadata["capacity"] != DEFAULT_CAPACITY
        or capacity == DEFAULT_CAPACITY
        or len(rows) != LAYERS + 3
        or rows[0].split("\t") != package_header(precision, DEFAULT_CAPACITY)
    ):
        raise ValueError("Expected the original four-card Qwen4 C128 package and a larger capacity")
    rows[0] = "\t".join(package_header(precision, capacity))
    metadata["capacity"] = capacity
    with tempfile.TemporaryDirectory(prefix="qwen4-context-", dir=output.parent) as staging:
        root = Path(staging)
        stage_rotary(base, inputs, root, capacity, checksums)
        for index in ATTENTION_LAYERS:
            name = f"layer-{index:02}"
            tag, device, _, core, _ = rows[index + 1].split("\t")
            if tag != "attention" or core != f"{name}/core":
                raise ValueError(f"Unexpected attention manifest row for {name}")
            stage_core(cores / name, root, index, precision, capacity, checksums)
            weights = Path(core) / "model.weight"
            change = (root / weights).stat().st_size - (base / weights).stat().st_size
            metadata["device_weight_bytes"][device] += change
        (root / "package.tsv").write_text("\n".join(rows) + "\n")
        (root / "package.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for name in ("package.json", "package.tsv", "input-assets/assets.json"):
            checksums[name] = digest(root / name)
        (root / "SHA256SUMS").write_text(
            "".join(f"{checksum}  {name}\n" for name, checksum in checksums.items())
        )
        root.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Verified C128 package")
    parser.add_argument("cores", type=Path, help="Context-specific attention export root")
    parser.add_argument("inputs", type=Path, help="Matching Qwen4 input assets")
    parser.add_argument("output", type=Path, help="New directory for the replacement files")
    parser.add_argument("--capacity", type=int, choices=PACKAGE_CAPACITIES[1:], default=512)
    args = parser.parse_args()
    stage_upgrade(args.base, args.cores, args.inputs, args.output, args.capacity)


if __name__ == "__main__":
    main()
