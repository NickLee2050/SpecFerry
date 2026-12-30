"""Check or widen the existing Qwen3.5 single-token decoder ONNX.

The six attention layers use a broadcast write slot and additive mask. Their
sequence length comes entirely from IO shapes. No weight or recurrent state
axis changes, including the unrelated 128-wide DeltaNet heads.

Run with --check to inspect an existing graph without writing another copy.
"""

from pathlib import Path

import onnx

from ..common.graph_io import ports, publish_model
from ..common.planner import plan


def context_axes(model: onnx.ModelProto, capacity: int):
    """Return sequence dimensions only after validating every KV pair and both masks."""
    graph = model.graph
    axes = plan(
        "onnx",
        action="context",
        capacity=capacity,
        inputs=list(ports(graph.input)),
        outputs=list(ports(graph.output)),
    )
    return [
        ports[index].type.tensor_type.shape.dim[axis]
        for ports, changes in ((graph.input, axes["inputs"]), (graph.output, axes["outputs"]))
        for index, axis in changes
    ]


def convert(source: Path, output: Path, capacity: int) -> None:
    publish_model(source, output, "widen", capacity=capacity)


def execute(args):
    if args.check:
        model = onnx.load(args.source)
        axes = context_axes(model, args.capacity)
        onnx.checker.check_model(model, full_check=True)
        return {"ports": len(axes)}
    convert(Path(args.source), Path(args.output), args.capacity)
