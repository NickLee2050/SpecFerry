"""Digest newly exported RKNN3 payloads before the conversion worker releases them."""

from pathlib import Path

from .planner import plan

GRAPH_FILES = ("model.rknn", "model.weight")


def digest(path: Path) -> str:
    return plan("export", action="digest", path=str(path.resolve()))


def record_artifacts(directory: Path) -> None:
    plan("export", action="record", directory=str(directory.resolve()))
