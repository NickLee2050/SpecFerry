"""Paths and deployment integrity for RKNN3 graph payloads."""

import hashlib
import os
from pathlib import Path

GRAPH_FILES = ("model.rknn", "model.weight")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_graph(source: Path, target: Path) -> int:
    """Hardlink one compiled graph and return the logical weight payload in bytes."""
    weight_bytes = (source / "model.weight").stat().st_size
    if not 0 < weight_bytes <= 1 << 30 or (source / "model.rknn").stat().st_size == 0:
        raise ValueError(f"Graph payload outside the RK1828 runtime range in {source}")
    target.mkdir(parents=True)
    for name in GRAPH_FILES:
        os.link(source / name, target / name)
    return weight_bytes


def link(source, dest, size):
    if source.stat().st_size != size:
        raise ValueError(f"Invalid tensor size in {source}")
    os.link(source, dest)
