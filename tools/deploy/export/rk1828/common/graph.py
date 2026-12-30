"""Compile a typed ONNX graph with its original IO types and explicit weight policy."""

from pathlib import Path

import onnx
from onnx import helper

from .artifacts import record_artifacts
from .compiler import compile_onnx


def compile_typed(source: Path, graph, directory: Path, cores: int, precision: str | None):
    inputs = [(p.name, p.type.tensor_type.elem_type) for p in graph.input]
    outputs = [(p.name, p.type.tensor_type.elem_type) for p in graph.output]
    compile_ports(source, directory, cores, precision, inputs=inputs, outputs=outputs)


def compile_ports(source, directory, cores, precision, *, inputs, outputs):
    def attributes(ports):
        return {
            name: {"dtype": str(helper.tensor_dtype_to_np_dtype(dtype))} for name, dtype in ports
        }

    compile_onnx(
        source,
        directory,
        inputs=attributes(inputs),
        outputs=attributes(outputs),
        cores=cores,
        precision=precision,
    )
    record_artifacts(directory)


def execute(args):
    from .graph_io import publish_model

    source = Path(args.source) if args.source else None
    if args.edit:
        source = Path(args.output)
        io = publish_model(args.source, source, **args.edit)
        if args.directory is not None:
            compile_ports(source, Path(args.directory), args.cores, args.precision, **io)
    else:
        graph = onnx.load(source, load_external_data=False).graph
        compile_typed(source, graph, Path(args.directory), args.cores, args.precision)
