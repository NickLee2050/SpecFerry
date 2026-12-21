"""Compile the fixed FP16 vocabulary and greedy selector for the RK1828 Qwen decoder."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

WIDTH = 1024
VOCABULARY = 248320
TILE = 7760


def fixed_vocabulary(source: Path, embedding: Path) -> onnx.ModelProto:
    """Preserve the validated final norm and replace the streamed projection and its IO."""
    if embedding.stat().st_size != 2 * VOCABULARY * WIDTH:
        raise ValueError("Expected the Qwen3.5-0.8B tied FP16 embedding table")
    model = onnx.load(source)
    graph = model.graph
    ports = {p.name: p.type.tensor_type for p in graph.input}
    shapes = {name: [d.dim_value for d in t.shape.dim] for name, t in ports.items()}
    if shapes != {"hidden": [1, WIDTH], "weight": [TILE, WIDTH]} or any(
        t.elem_type != TensorProto.FLOAT16 for t in ports.values()
    ):
        raise ValueError("Unexpected streamed head inputs")
    transpose, projection = graph.node[-2:]
    if (
        transpose.op_type != "Transpose"
        or list(transpose.output) != ["col"]
        or projection.op_type != "MatMul"
        or list(projection.input) != ["weight", "col"]
        or list(projection.output) != ["logits"]
        or len(transpose.input) != 1
    ):
        raise ValueError("Expected the validated streamed Qwen projection")
    normalized = transpose.input[0]
    table = np.memmap(embedding, dtype="<f2", mode="r", shape=(VOCABULARY, WIDTH))
    graph.initializer.append(numpy_helper.from_array(table, name="weight"))
    graph.input.remove(next(p for p in graph.input if p.name == "weight"))
    del graph.node[-2:]
    graph.node.extend(
        [
            helper.make_node("Gemm", [normalized, "weight"], ["logits"], name="logits", transB=1),
            helper.make_node("ArgMax", ["logits"], ["id64"], name="id64", axis=1, keepdims=1),
            helper.make_node("Cast", ["id64"], ["id"], name="id", to=TensorProto.INT32),
        ]
    )
    del graph.output[:]
    graph.output.extend(
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT16, [1, VOCABULARY]),
            helper.make_tensor_value_info("id", TensorProto.INT32, [1, 1]),
        ]
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    if __package__:
        from .qwen_compile import compile_graph
    else:
        from qwen_compile import compile_graph

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("streamed_head", type=Path, help="Original M1 head ONNX with final norm")
    parser.add_argument("embedding", type=Path, help="Tied FP16 embedding.bin from that checkpoint")
    parser.add_argument("output", type=Path, help="New deployment directory")
    args = parser.parse_args()
    model = fixed_vocabulary(args.streamed_head, args.embedding)
    compile_graph(model, args.output, cores=8)


if __name__ == "__main__":
    main()
