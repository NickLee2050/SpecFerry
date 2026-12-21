"""Compile a typed ONNX graph with its original IO types and explicit weight policy."""

import argparse
import json
from pathlib import Path

import onnx
from onnx import helper

from .artifacts import GRAPH_FILES, digest
from .compiler import compile_onnx


def compile_typed(source: Path, graph, directory: Path, cores: int, precision: str | None):
    def attributes(ports):
        return {
            p.name: {"dtype": str(helper.tensor_dtype_to_np_dtype(p.type.tensor_type.elem_type))}
            for p in ports
        }

    compile_onnx(
        source,
        directory,
        inputs=attributes(graph.input),
        outputs=attributes(graph.output),
        cores=cores,
        precision=precision,
    )
    digests = {name: digest(directory / name) for name in GRAPH_FILES}
    (directory / "sha256.json").write_text(json.dumps(digests, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing ONNX model with static tensor types")
    parser.add_argument("output", type=Path, help="Fresh RKNN3 output directory")
    parser.add_argument("--cores", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument(
        "--precision", choices=("unquantized", "w4a16", "w6a16", "w8a16"), required=True
    )
    args = parser.parse_args()
    precision = None if args.precision == "unquantized" else args.precision
    graph = onnx.load(args.source, load_external_data=False).graph
    args.output.mkdir()
    compile_typed(args.source, graph, args.output, args.cores, precision)


if __name__ == "__main__":
    main()
