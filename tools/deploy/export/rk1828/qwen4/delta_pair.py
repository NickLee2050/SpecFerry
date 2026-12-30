"""Join one Qwen4 DeltaNet residual and its neighbor's projection for W8A16 Decode.

Start from the verified layer-NN directories under delta-two-graph. The two
FP32 recurrent updates still run on the host. The joined graph must expose
the first layer's residual as well as the second layer's projection and scales.
The second residual graph consumes that same row after its recurrent update.
"""

from pathlib import Path

from ..common.artifacts import record_artifacts
from ..common.graph_io import publish_model
from ..common.planner import plan
from ..qwen4_delta_prefill import compile_graph


def export_pair(source: Path, output: Path, layer: int, *, compile_w8: bool = False) -> None:
    if output.exists():
        raise FileExistsError(output)
    root = str(source.resolve())
    post, pre = plan("graph", action="delta-pair", source=root, layer=layer)
    output.mkdir(parents=True)
    joined = output / "model.onnx"
    io = publish_model(post, joined, "join-delta", pre=pre)
    inputs = tuple(name for name, _ in io["inputs"])
    outputs = tuple(name for name, _ in io["outputs"])

    plan(
        "graph",
        action="delta-record",
        source=root,
        output=str(output.resolve()),
        record=dict(kind="pair", layer=layer, inputs=inputs, outputs=outputs),
    )
    if compile_w8:
        target = output / "w8a16"
        compile_graph(joined, target, inputs, outputs)
        record_artifacts(target)


def execute(args):
    export_pair(Path(args.source), Path(args.output), args.layer, compile_w8=args.compile)
