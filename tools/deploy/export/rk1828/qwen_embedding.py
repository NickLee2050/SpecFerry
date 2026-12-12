"""Compile the entire Qwen3.5-0.8B FP16 input table into eight resident lookup graphs."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .qwen_compile import compile_graph
from .qwen_head import VOCABULARY, WIDTH

SHARDS = 8


def embedding_graph(table: np.ndarray) -> onnx.ModelProto:
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "token"], ["hidden"], name="embedding", axis=0)],
        "Fixed FP16 token embedding",
        [helper.make_tensor_value_info("token", TensorProto.INT32, [1])],
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT16, [1, WIDTH])],
        [numpy_helper.from_array(table, name="table")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "embedding", type=Path, help="Tied FP16 embedding.bin from the decoder deployment"
    )
    parser.add_argument("output", type=Path, help="New directory to hold all eight graphs")
    args = parser.parse_args()
    if args.embedding.stat().st_size != 2 * VOCABULARY * WIDTH:
        raise ValueError("Expected the Qwen3.5-0.8B tied FP16 embedding table")
    table = np.memmap(args.embedding, dtype="<f2", mode="r", shape=(VOCABULARY, WIDTH))
    args.output.mkdir()
    rows = VOCABULARY // SHARDS
    for index in range(SHARDS):
        model = embedding_graph(table[index * rows : (index + 1) * rows])
        compile_graph(model, args.output / f"embed-{index}", cores=1)


if __name__ == "__main__":
    main()
