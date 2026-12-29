"""Read sealed NP101 Qwen snapshots for an offline tensor comparison only."""

import json
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.validate.qwen3_5.generation import TOLERANCES


def _checked_file(path: Path, size: int):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"missing or wrong-size snapshot: {path}")
    return str(path.resolve())


def _snapshot_pairs(fixture: Path, device: Path, scratch: Path):
    request = json.loads((fixture / "request.json").read_text())
    reference = json.loads((fixture / "reference.json").read_text())
    capacity, repeats = request["capacity"], request["repeats"]
    consumed = reference["consumed"]
    if (
        any(type(n) is not int for n in (capacity, consumed, repeats))
        or not 0 < consumed <= capacity
        or not 1 <= repeats <= 3
    ):
        raise ValueError("invalid Qwen request extent")
    specs = reference["snapshots"]
    if set(specs) != {"hidden", "recurrent", "keys", "values"} or specs["keys"] != specs["values"]:
        raise ValueError("expected hidden, recurrent and matching K/V contracts")
    for name, spec in specs.items():
        shape, dtype = spec["shape"], spec["dtype"]
        if (
            dtype not in ("<f2", "<f4")
            or not isinstance(shape, list)
            or not shape
            or any(type(n) is not int or n <= 0 for n in shape)
        ):
            raise ValueError(f"invalid snapshot shape or dtype: {name}")
        elements = math.prod(shape)
        width = np.dtype(dtype).itemsize
        size = elements * width
        expected = _checked_file(fixture / f"expected.{name}.bin", size)
        kv = name in ("keys", "values")
        if kv and (len(shape) != 4 or shape[2] != consumed):
            raise ValueError("K/V shape differs from the consumed extent")
        tolerance = TOLERANCES[
            "fp32_state_from_fp16_pipeline" if name == "recurrent" else "fp16_pipeline"
        ]
        for index in range(repeats):
            actual = device / f"measured.{index}.{name}.bin"
            source = _checked_file(actual, size // consumed * capacity if kv else size)
            if kv and capacity != consumed:
                # Across heads the visible slots are not one contiguous prefix.
                full_shape = (*shape[:2], capacity, shape[3])
                full = np.memmap(source, dtype=dtype, mode="r", shape=full_shape)
                visible = scratch / actual.name
                np.ascontiguousarray(full[:, :, :consumed]).tofile(visible)
                source = _checked_file(visible, size)
            yield {
                "id": f"request.{index}.{name}",
                "reference": expected,
                "actual": source,
                "dtype": f"f{8 * width}",
                "elements": elements,
                **tolerance,
            }


@contextmanager
def snapshot_batch(fixture: Path, device: Path):
    """Yield a temporary JSONL manifest. Keep all ordered checks in evaluate_generation."""
    with TemporaryDirectory(prefix="specferry-qwen-") as temporary:
        scratch = Path(temporary)
        manifest = scratch / "pairs.jsonl"
        with manifest.open("x", encoding="utf-8") as stream:
            for pair in _snapshot_pairs(fixture, device, scratch):
                stream.write(json.dumps(pair, allow_nan=False) + "\n")
        yield manifest
