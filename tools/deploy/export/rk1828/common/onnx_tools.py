"""Operations that require the upstream ONNX implementation."""

import onnx


def execute(args):
    if args.action == "check":
        onnx.checker.check_model(args.source, full_check=True)
    elif args.action == "gate":
        onnx.utils.extract_model(args.source, args.output, ["hidden"], ["attn_scales"])
    elif args.action == "opset19":
        from onnx import version_converter

        onnx.save(version_converter.convert_version(onnx.load(args.source), 19), args.output)
    else:
        raise ValueError("Unknown ONNX library operation")
