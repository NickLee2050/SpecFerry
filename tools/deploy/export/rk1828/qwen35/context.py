"""Check or widen the existing Qwen3.5 single-token decoder ONNX.

The six attention layers use a broadcast write slot and additive mask. Their
sequence length comes entirely from IO shapes. No weight or recurrent state
axis changes, including the unrelated 128-wide DeltaNet heads.

Run with --check to inspect an existing graph without writing another copy.
"""

import argparse
from pathlib import Path

import onnx

from .layout import (
    ATTENTION_LAYERS,
    ATTENTION_WIDTH,
    DEFAULT_CAPACITY,
    EXPORT_CAPACITIES,
    KV_HEADS,
)


def context_axes(model: onnx.ModelProto, capacity: int):
    """Return only verified sequence axes, including both sides of every KV pair."""
    if capacity not in EXPORT_CAPACITIES:
        raise ValueError(f"Unsupported Qwen3.5 context capacity {capacity}")
    axes = []
    for direction, ports in (("past", model.graph.input), ("present", model.graph.output)):
        expected = {
            f"L{layer}_{direction}_{field}": ((KV_HEADS, capacity, ATTENTION_WIDTH), 1)
            for layer in ATTENTION_LAYERS
            for field in ("key", "value")
        }
        if direction == "past":
            expected["mask"] = ((1, 1, capacity), 2)
            expected["slot"] = ((1, capacity, 1), 1)
        for port in ports:
            if port.name not in ("mask", "slot") and not port.name.endswith(("_key", "_value")):
                continue
            if port.name not in expected:
                raise ValueError(f"Unexpected or duplicate decoder context port {port.name}")
            shape, axis = expected.pop(port.name)
            tensor = port.type.tensor_type
            actual = tuple(d.dim_value for d in tensor.shape.dim)
            if tensor.elem_type != onnx.TensorProto.FLOAT16 or actual != shape:
                raise ValueError(f"Expected {port.name} to be FP16 {shape}, got {actual}")
            axes.append(tensor.shape.dim[axis])
        if expected:
            raise ValueError(f"Missing {direction} context ports {sorted(expected)}")
    return axes


def widen(model: onnx.ModelProto, capacity: int) -> None:
    """Change a freshly loaded C128 graph in memory after validating the entire interface."""
    if capacity not in EXPORT_CAPACITIES or capacity <= DEFAULT_CAPACITY:
        raise ValueError("Expected a larger offline context capacity")
    for axis in context_axes(model, DEFAULT_CAPACITY):
        axis.dim_value = capacity
    onnx.checker.check_model(model, full_check=True)


def convert(source: Path, output: Path, capacity: int) -> None:
    if output.exists():
        raise FileExistsError(output)
    model = onnx.load(source)
    widen(model, capacity)
    with output.open("xb") as stream:
        onnx.save(model, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Single-token ONNX graph")
    parser.add_argument("output", type=Path, nargs="?", help="New ONNX file for the wider graph")
    parser.add_argument("--capacity", type=int, choices=EXPORT_CAPACITIES, required=True)
    parser.add_argument("--check", action="store_true", help="Validate the source at --capacity")
    args = parser.parse_args()
    if args.check:
        if args.output is not None:
            parser.error("--check does not accept an output path")
        model = onnx.load(args.source)
        axes = context_axes(model, args.capacity)
        onnx.checker.check_model(model, full_check=True)
        print(f"Validated {len(axes)} context ports at C{args.capacity}")
    else:
        if args.output is None:
            parser.error("Supply a new output path or use --check")
        convert(args.source, args.output, args.capacity)


if __name__ == "__main__":
    main()
