"""Compile a W8A16 Qwen4 DeltaNet M8 projection and matching M1 injection gate."""

from pathlib import Path

from onnx.utils import extract_model

from tools.deploy.export.rk1828.common.compiler import compile_onnx, fp16_ports
from tools.deploy.export.rk1828.common.graph_io import publish_model
from tools.deploy.export.rk1828.common.planner import plan

BLOCK_ROWS = 8


def compile_graph(
    source: Path, directory: Path, inputs: tuple[str, ...], outputs: tuple[str, ...]
) -> None:
    directory.mkdir()
    compile_onnx(
        source,
        directory,
        inputs=fp16_ports(inputs),
        outputs=fp16_ports(outputs),
        cores=1,
        precision="w8a16",
        enable_moe_tc=False,
        verbose=True,
    )


def execute(args):
    args.output = Path(args.output)
    args.source = Path(args.source)
    args.output.mkdir()
    stage = "post" if args.post else "pre"
    source = args.output / f"{stage}.onnx"
    io = publish_model(args.source, source, "resize-mixer", rows=BLOCK_ROWS, stage=stage)
    inputs = tuple(name for name, _ in io["inputs"])
    outputs = tuple(name for name, _ in io["outputs"])
    compile_graph(source, args.output / stage, inputs, outputs)
    if not args.post:
        # Keep the M1 gate because M8 changes its low-end saturation.
        gate = args.output / "gate.onnx"
        extract_model(str(args.source), str(gate), ["hidden"], ["attn_scales"])
        compile_graph(gate, args.output / "gate", ("hidden",), ("attn_scales",))
    plan(
        "graph",
        action="delta-record",
        source=str(args.source.resolve()),
        output=str(args.output.resolve()),
        record=dict(kind="prefill", stage=stage),
    )
