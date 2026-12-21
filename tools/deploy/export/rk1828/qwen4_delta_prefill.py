"""Compile a W8A16 Qwen4 DeltaNet M8 projection and matching M1 injection gate."""

import argparse
import json
from pathlib import Path

import onnx
from onnx import numpy_helper
from onnx.utils import extract_model

if __package__:
    from .common.artifacts import GRAPH_FILES, digest
    from .common.compiler import compile_onnx, fp16_ports
else:
    from common.artifacts import GRAPH_FILES, digest
    from common.compiler import compile_onnx, fp16_ports

BLOCK_ROWS = 8


def export_block(
    source: Path, output: Path, widths: dict[str, int], reshapes: dict[str, list[int]]
) -> None:
    reshapes = reshapes.copy()
    model = onnx.load(source)
    ports = {value.name: value for value in (*model.graph.input, *model.graph.output)}
    for name, width in widths.items():
        dims = ports[name].type.tensor_type.shape.dim
        if [dim.dim_value for dim in dims] != [1, 1, width]:
            raise ValueError(f"Unexpected M1 port shape for {name}")
        dims[1].dim_value = BLOCK_ROWS
    for tensor in model.graph.initializer:
        if tensor.name in reshapes:
            shape = numpy_helper.to_array(tensor).copy()
            if shape.tolist() != reshapes.pop(tensor.name):
                raise ValueError(f"Unexpected M1 reshape {tensor.name}")
            shape[1] = BLOCK_ROWS
            tensor.CopyFrom(numpy_helper.from_array(shape, tensor.name))
    if reshapes:
        raise ValueError(f"Missing M1 reshapes: {list(reshapes)}")
    onnx.checker.check_model(model)
    onnx.save(model, output)


def compile_graph(
    source: Path, directory: Path, inputs: tuple[str, ...], outputs: tuple[str, ...]
) -> None:
    directory.mkdir()
    compile_onnx(
        source,
        directory,
        inputs=fp16_ports(inputs),
        outputs=fp16_ports(outputs),
        cores=1,
        precision="w8a16",
        enable_moe_tc=False,
        verbose=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original W8A16 layer's M1 ONNX source")
    parser.add_argument("output", type=Path)
    parser.add_argument("--post", action="store_true", help="Compile the M8 residual/MoE suffix")
    args = parser.parse_args()
    args.output.mkdir()
    if args.post:
        suffix = args.output / "post.onnx"
        export_block(
            args.source,
            suffix,
            {"delta": 4096, "hidden": 8192, "attn_scales": 4, "output": 8192},
            {
                "after_attn_row_shape": [1, 1, 8192],
                "mlp_row_shape": [1, 1, 8192],
                "mlp_lane_shape": [1, 1, 4, 2048],
                "output_row_shape": [1, 1, 8192],
            },
        )
        compile_graph(suffix, args.output / "post", ("delta", "hidden", "attn_scales"), ("output",))
        stages = ("post",)
    else:
        projection = args.output / "pre.onnx"
        gate = args.output / "gate.onnx"
        export_block(
            args.source,
            projection,
            {"hidden": 8192, "projection": 12352, "attn_scales": 4},
            {"attn_row_shape": [1, 1, 8192], "attn_lane_shape": [1, 1, 4, 2048]},
        )
        # M8 changes the gate's low-end saturation. Preserve the M1 injection values.
        extract_model(str(args.source), str(gate), ["hidden"], ["attn_scales"])
        compile_graph(projection, args.output / "pre", ("hidden",), ("projection", "attn_scales"))
        compile_graph(gate, args.output / "gate", ("hidden",), ("attn_scales",))
        stages = ("pre", "gate")
    artifacts = {}
    for stage in stages:
        for name in GRAPH_FILES:
            path = args.output / stage / name
            artifacts[str(path.relative_to(args.output))] = digest(path)
    (args.output / "provenance.json").write_text(
        json.dumps({"source_sha256": digest(args.source), "artifacts": artifacts}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
