"""Adapt an archived Qwen3.5-0.8B M1 or M8 DeltaNet ONNX graph to RK1828."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def select_history_columns(model):
    graph = model.graph
    (hidden,) = (port for port in graph.input if port.name == "hidden")
    rows = hidden.type.tensor_type.shape.dim[0].dim_value
    if rows not in (1, 8):
        raise ValueError("Expected an M1 or M8 DeltaNet graph")
    ports = {port.name: port.type.tensor_type for port in graph.input}
    recurrent = ports["past_recurrent"]
    history = ports["past_convolution"]
    if recurrent.elem_type != TensorProto.FLOAT or [d.dim_value for d in recurrent.shape.dim] != [
        16,
        128,
        128,
    ]:
        raise ValueError("Expected the Qwen FP32 recurrent state")
    if history.elem_type != TensorProto.FLOAT16 or [d.dim_value for d in history.shape.dim] != [
        6144,
        4,
    ]:
        raise ValueError("Expected four FP16 convolution history columns")
    constants = {item.name: item for item in graph.initializer}
    selectors = [n for n in graph.node if n.name.split(".")[-1] == "retained_history"]
    if len(selectors) != rows or "history_shift_weights" in constants:
        raise ValueError("Expected one unmodified history slice per row")
    for node in selectors:
        if (
            node.op_type != "Slice"
            or len(node.input) != 5
            or [numpy_helper.to_array(constants[name]).tolist() for name in node.input[1:]]
            != [[1], [4], [1], [1]]
        ):
            raise ValueError("Unexpected convolution history slice")
        # The 1.2.0 compiler cycles between Slice and Gather on this fixed window.
        # Multiplication by a one-hot column selector preserves finite FP16 inputs.
        node.CopyFrom(
            helper.make_node(
                "MatMul",
                [node.input[0], "history_shift_weights"],
                list(node.output),
                name="history_columns" if rows == 1 else node.name + "_columns",
            )
        )
    weights = np.eye(4, k=-1, dtype=np.float16)[:, :3].copy()
    graph.initializer.append(numpy_helper.from_array(weights, "history_shift_weights"))
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="NP101 reference DeltaNet ONNX")
    parser.add_argument("output", type=Path, help="new ONNX file for RKNN3 conversion")
    args = parser.parse_args()
    model = select_history_columns(onnx.load(args.source))
    with args.output.open("xb") as stream:
        onnx.save(model, stream)


if __name__ == "__main__":
    main()
