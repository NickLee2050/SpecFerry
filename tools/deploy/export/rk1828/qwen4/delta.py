"""Export the Qwen4 grouped DeltaNet block between the M-row projection and residual.

This is an offline numerical control. It consumes FP32 projection rows and the
same channel-major convolution history and FP32 state as the host M1 update.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx

from ..common.deltanet import WIDTHS, DeltaGraph
from ..qwen_delta_chunk import QWEN4
from .layout import CONVOLUTION_TAPS

KEY_WIDTH = QWEN4.key_heads * QWEN4.key_dim
VALUE_WIDTH = QWEN4.value_heads * QWEN4.value_dim
CHANNELS = 2 * KEY_WIDTH + VALUE_WIDTH
PROJECTION = CHANNELS + VALUE_WIDTH + 2 * QWEN4.value_heads
WEIGHTS = CHANNELS * CONVOLUTION_TAPS + 2 * QWEN4.value_heads + QWEN4.value_dim


def _slice(graph, name, begin, end, axis):
    return graph.op(
        "Slice",
        name,
        graph.constant([begin], np.int64),
        graph.constant([end], np.int64),
        graph.constant([axis], np.int64),
    )


def _filter(graph, history, channels, kernel):
    # Channel histories run oldest first. Discard the oldest tap before processing row 0.
    op, multiply = graph.op, graph.multiply
    sequence = op("Concat", op("Transpose", history, perm=[1, 0]), channels, axis=0)
    filtered = None
    for tap in range(CONVOLUTION_TAPS):
        rows = _slice(graph, sequence, tap + 1, tap + 1 + graph.width, 0)
        term = multiply(rows, graph.constant(kernel[:, tap]))
        filtered = term if filtered is None else graph.add(filtered, term)
    following = _slice(graph, sequence, graph.width, graph.width + CONVOLUTION_TAPS, 0)
    return multiply(filtered, op("Sigmoid", filtered)), following


def _normalize(graph, rows, scale):
    op, multiply = graph.op, graph.multiply
    values = graph.reshape(rows, [-1, QWEN4.key_dim])
    squared = op("ReduceSum", multiply(values, values), axes=[1], keepdims=1)
    length = op("Sqrt", graph.add(squared, graph.constant(1e-6)))
    return multiply(values, op("Div", graph.constant(scale), length))


def build_projected_chunk(width: int, weights: np.ndarray) -> onnx.ModelProto:
    """Use the packed host-delta.f32 weight order validated by the native M1 bridge."""
    if weights.shape != (WEIGHTS,) or weights.dtype != np.float32 or not np.isfinite(weights).all():
        raise ValueError(f"Expected {WEIGHTS} finite Qwen4 FP32 DeltaNet weights")
    taps = CHANNELS * CONVOLUTION_TAPS
    kernel, bias, log_a, norm = np.split(
        weights, [taps, taps + QWEN4.value_heads, taps + 2 * QWEN4.value_heads]
    )
    graph = DeltaGraph(width, QWEN4)
    op, multiply, constant, reshape = graph.op, graph.multiply, graph.constant, graph.reshape
    projection = graph.input("projection", width, PROJECTION)
    history = graph.input("past_convolution", CHANNELS, CONVOLUTION_TAPS)
    state = graph.input("past_recurrent", *QWEN4.state_shape)

    end_gate = CHANNELS + VALUE_WIDTH
    end_a = end_gate + QWEN4.value_heads
    channels = _slice(graph, projection, 0, CHANNELS, 1)
    gate = _slice(graph, projection, CHANNELS, end_gate, 1)
    a = _slice(graph, projection, end_gate, end_a, 1)
    b = _slice(graph, projection, end_a, PROJECTION, 1)

    filtered, final_history = _filter(graph, history, channels, kernel.reshape(CHANNELS, -1))
    query_rows = _slice(graph, filtered, 0, KEY_WIDTH, 1)
    key_rows = _slice(graph, filtered, KEY_WIDTH, 2 * KEY_WIDTH, 1)
    value = _slice(graph, filtered, 2 * KEY_WIDTH, CHANNELS, 1)
    query = _normalize(graph, query_rows, 1.0 / np.sqrt(QWEN4.key_dim))
    key = _normalize(graph, key_rows, 1.0)
    beta = op("Sigmoid", b)
    duration = op("Softplus", graph.add(a, constant(bias)))
    decay = op("Exp", multiply(op("Neg", op("Exp", constant(log_a))), duration))

    result, final_state = graph.solve(beta, decay, key, query, value, state)
    rows = reshape(result, [-1, QWEN4.value_dim])
    mean = op("ReduceMean", multiply(rows, rows), axes=[1], keepdims=1)
    inv_rms = op("Reciprocal", op("Sqrt", graph.add(mean, constant(1e-6))))
    normalized = multiply(multiply(rows, inv_rms), constant(norm))
    output = graph.output("delta", width, VALUE_WIDTH)
    op("Mul", reshape(normalized, [width, VALUE_WIDTH]), op("Sigmoid", gate), output=output)
    convolution = graph.output("present_convolution", CHANNELS, CONVOLUTION_TAPS)
    op("Transpose", final_history, perm=[1, 0], output=convolution)
    recurrent = graph.output("present_recurrent", *QWEN4.state_shape)
    reshape(final_state, QWEN4.state_shape, recurrent)
    return graph.model()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="The layer's host-delta.f32")
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", choices=WIDTHS, type=int, required=True)
    args = parser.parse_args()
    model = build_projected_chunk(args.width, np.fromfile(args.weights, dtype="<f4"))
    with args.output.open("xb") as stream:
        onnx.save(model, stream)


if __name__ == "__main__":
    main()
