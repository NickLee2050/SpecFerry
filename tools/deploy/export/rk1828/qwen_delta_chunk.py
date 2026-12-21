"""Export the isolated balanced DeltaNet solve for Qwen3.5 or grouped-head Qwen4."""

import argparse
from pathlib import Path

import onnx

if __package__:
    from .common.deltanet import WIDTHS, DeltaGeometry, DeltaGraph
    from .qwen4.layout import DELTA_DIMS as QWEN4_DIMENSIONS
    from .qwen35.layout import DELTA_DIMS as QWEN35_DIMENSIONS
else:
    from common.deltanet import WIDTHS, DeltaGeometry, DeltaGraph
    from qwen4.layout import DELTA_DIMS as QWEN4_DIMENSIONS
    from qwen35.layout import DELTA_DIMS as QWEN35_DIMENSIONS

QWEN35 = DeltaGeometry(**QWEN35_DIMENSIONS)
QWEN4 = DeltaGeometry(**QWEN4_DIMENSIONS)
HEADS, DIM = QWEN35.value_heads, QWEN35.value_dim
MODELS = {"qwen3.5-0.8b": QWEN35, "qwen4-9b-a3b": QWEN4}


def build_chunk(width: int, shape: DeltaGeometry = QWEN35) -> onnx.ModelProto:
    """Preserve the original Qwen3.5 front and tail ports and the flattened FP32 state."""
    graph = DeltaGraph(width, shape)
    rows = width * shape.value_heads
    keys = width * shape.key_heads
    key_name = "L0_key_norm_rounded_fp32" if shape == QWEN35 else "L0_key_norm_fp32"
    result, final = graph.solve(
        graph.input("L0_beta_heads", rows, 1, 1),
        graph.input("L0_decay_heads", rows, 1, 1),
        graph.input(key_name, keys, 1, shape.key_dim),
        graph.input("L0_scaled_query_fp32", keys, 1, shape.key_dim),
        graph.input("L0_value_fp32", rows, 1, shape.value_dim),
        graph.input("L0_past_recurrent", *shape.state_shape),
    )
    out = graph.output("L0_core_fp32", rows, 1, shape.value_dim)
    state = graph.output("L0_present_recurrent", *shape.state_shape)
    graph.reshape(result, [rows, 1, shape.value_dim], out)
    graph.reshape(final, shape.state_shape, state)
    return graph.model()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=WIDTHS, required=True)
    parser.add_argument("--model", choices=MODELS, default="qwen3.5-0.8b")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = build_chunk(args.width, MODELS[args.model])
    with args.output.open("xb") as stream:
        onnx.save(model, stream)


if __name__ == "__main__":
    main()
