"""Export the isolated Qwen3.5-0.8B balanced DeltaNet solve used in Prefill replays."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HEADS = 16
DIM = 128
WIDTHS = (32, 64)


def build_chunk(width: int) -> onnx.ModelProto:
    """Keep the original token-major front and tail ports and the flattened FP32 state."""
    if width not in WIDTHS:
        raise ValueError(f"Expected a chunk width in {WIDTHS}")
    levels = width.bit_length() - 1
    nodes = []
    constants = []

    def port(name, *shape):
        return helper.make_tensor_value_info("L0_" + name, TensorProto.FLOAT, shape)

    def constant(value, dtype=np.float32):
        name = f"c{len(constants)}"
        constants.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(kind, *args, output=None, **attributes):
        name = output or f"n{len(nodes)}"
        nodes.append(helper.make_node(kind, args, [name], name=name, **attributes))
        return name

    def reshape(value, shape, output=None):
        return op("Reshape", value, constant(shape, np.int64), output=output)

    def matmul(left, right):
        return op("MatMul", left, right)

    def multiply(left, right):
        return op("Mul", left, right)

    def add(left, right):
        return op("Add", left, right)

    rows = width * HEADS
    inputs = [
        port("beta_heads", rows, 1, 1),
        port("decay_heads", rows, 1, 1),
        port("key_norm_rounded_fp32", rows, 1, DIM),
        port("scaled_query_fp32", rows, 1, DIM),
        port("value_fp32", rows, 1, DIM),
        port("past_recurrent", HEADS * DIM, DIM),
    ]
    outputs = [
        port("core_fp32", rows, 1, DIM),
        port("present_recurrent", HEADS * DIM, DIM),
    ]
    beta, decay, key, query, value = [
        op("Transpose", reshape(item.name, [width, HEADS, -1]), perm=[1, 0, 2])
        for item in inputs[:5]
    ]
    state = reshape(inputs[5].name, [HEADS, DIM, DIM])

    # Entry (i, j) transports the update at j through decays j+1 ... i.
    # Products avoid division by small or zero cumulative decays.
    eye = np.eye(width, dtype=np.float32)[None]
    step = multiply(decay, constant(np.eye(width, k=-1)[None]))
    transport = add(step, constant(eye))
    for _ in range(levels - 1):
        step = matmul(step, step)
        transport = add(transport, matmul(step, transport))
    prefix = matmul(transport, multiply(decay, constant(eye[:, :, :1])))
    last = op("ReduceSum", multiply(transport, constant(eye[:, :, -1:])), axes=[1], keepdims=1)

    key_t = op("Transpose", key, perm=[0, 2, 1])
    lower = multiply(
        multiply(beta, matmul(key, key_t)),
        multiply(transport, constant(-np.tril(np.ones_like(eye), -1))),
    )
    rhs = multiply(beta, op("Sub", value, multiply(prefix, matmul(key, state))))

    # Invert I - lower by joining adjacent diagonal blocks. Only the lower-left
    # coupling is new at each level. Its contribution has a positive sign here
    # because the matrix being inverted contains the negative of that coupling.
    row, col = np.indices((width, width))
    for level in range(levels):
        size = 1 << level
        mask = (row // size % 2 == 1) & (row // size == col // size + 1)
        link = multiply(lower, constant(mask[None]))
        if level == 0:
            inverse = add(link, constant(eye))
        else:
            inverse = add(inverse, matmul(matmul(inverse, link), inverse))
    update = matmul(inverse, rhs)
    result = add(
        multiply(prefix, matmul(query, state)),
        matmul(multiply(matmul(query, key_t), transport), update),
    )
    final = add(
        multiply(matmul(last, multiply(decay, constant(eye[:, :, :1]))), state),
        matmul(multiply(key_t, last), update),
    )
    reshape(op("Transpose", result, perm=[1, 0, 2]), [rows, 1, DIM], outputs[0].name)
    reshape(final, [HEADS * DIM, DIM], outputs[1].name)
    graph = helper.make_graph(nodes, "parallel", inputs, outputs, constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=WIDTHS, required=True)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = build_chunk(args.width)
    with args.output.open("xb") as stream:
        onnx.save(model, stream)


if __name__ == "__main__":
    main()
