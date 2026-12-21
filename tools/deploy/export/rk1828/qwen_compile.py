"""Compile one unquantized Qwen ONNX graph into a fresh RKNN3 deployment directory."""

from pathlib import Path

import onnx

if __package__:
    from .common.graph import compile_typed
else:
    from common.graph import compile_typed


def compile_graph(model: onnx.ModelProto, output: Path, cores: int) -> None:
    output.mkdir()
    source = output / "model.onnx"
    onnx.save(model, source)
    compile_typed(source, model.graph, output, cores, precision=None)
