"""W8 shared-expert controls. Exclude the scalar mixture gate and routed experts."""

from pathlib import Path

import onnx

from ..common.compiler import compile_onnx, fp16_ports


def execute(args):
    path = Path(args.path)
    onnx.checker.check_model(str(path))
    compile_onnx(
        path,
        path.parent,
        inputs=fp16_ports(("mixed" if args.part == "down" else "hidden",)),
        outputs=fp16_ports(("mixed" if args.part == "expand" else "output",)),
        cores=args.cores,
        precision="w8a16",
    )
