"""Join one Qwen4 DeltaNet residual and its neighbor's projection for W8A16 Decode.

Start from the verified layer-NN directories under delta-two-graph. The two
FP32 recurrent updates still run on the host. The joined graph must expose
the first layer's residual as well as the second layer's projection and scales.
The second residual graph consumes that same row after its recurrent update.
"""

import argparse
import json
from pathlib import Path

import onnx

from ..common.artifacts import GRAPH_FILES, digest
from ..qwen4_delta_prefill import compile_graph
from .delta import PROJECTION, VALUE_WIDTH
from .layout import ATTENTION_LAYERS, HIDDEN

# The paired placement starts each eligible two-DeltaNet worker just after
# an attention layer. Layers 0 and 1 have an intervening embedding operation.
PAIR_STARTS = tuple(index + 1 for index in ATTENTION_LAYERS[:-1])
STREAMS = 4
ROW = STREAMS * HIDDEN
INPUTS = {"delta": VALUE_WIDTH, "hidden": ROW, "attn_scales": STREAMS}
OUTPUTS = ("output", "projection", "next_attn_scales")


def _require_ports(ports, widths: dict[str, int]) -> None:
    if tuple(port.name for port in ports) != tuple(widths):
        raise ValueError(f"Expected ordered Qwen4 ports {tuple(widths)}")
    for port in ports:
        tensor = port.type.tensor_type
        shape = [dim.dim_value for dim in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != [1, 1, widths[port.name]]:
            raise ValueError(f"Unexpected M1 FP32 source port {port.name}")


def _join(post: onnx.ModelProto, pre: onnx.ModelProto) -> None:
    """Consume two private ONNX models and extend the residual graph in place."""
    if post.ir_version != pre.ir_version or any(
        opset not in post.opset_import for opset in pre.opset_import
    ):
        raise ValueError("Incompatible ONNX versions for the two DeltaNet graphs")
    residual, projection = post.graph, pre.graph
    _require_ports(residual.input, INPUTS)
    _require_ports(residual.output, {"output": ROW})
    _require_ports(projection.input, {"hidden": ROW})
    _require_ports(projection.output, {"projection": PROJECTION, "attn_scales": STREAMS})
    experts = [node for node in residual.node if node.op_type == "exUnifiedMoE"]
    if len(experts) != 1 or experts[0].domain != "rknn":
        raise ValueError("Expected one RKNN mixture of experts in the residual graph")
    attrs = {attr.name: attr.i for attr in experts[0].attribute}
    if attrs.get("n_routed_experts") != 48 or attrs.get("num_experts_per_token") != 8:
        raise ValueError("Expected eight active experts among 48")

    # The two graphs use the same name for different injection scales. Rename
    # both the producer and any internal consumers in the following projection.
    aliases = {"hidden": "output", "attn_scales": "next_attn_scales"}
    for node in projection.node:
        for index, name in enumerate(node.input):
            if name in aliases:
                node.input[index] = aliases[name]
        for index, name in enumerate(node.output):
            if name == "attn_scales":
                node.output[index] = aliases[name]
    projection.output[1].name = aliases["attn_scales"]
    residual.node.extend(projection.node)
    residual.initializer.extend(projection.initializer)
    residual.output.extend(projection.output)
    onnx.checker.check_model(post, full_check=True)


def _source(root: Path, layer: int, name: str) -> Path:
    directory = root / f"layer-{layer:02d}"
    report = json.loads((directory / "compiled.json").read_text())
    if report.get("layer") != layer or report.get("verified_checkpoint") is not True:
        raise ValueError(f"Missing verified DeltaNet conversion for layer {layer}")
    return directory / name


def export_pair(source: Path, output: Path, layer: int, *, compile_w8: bool = False) -> None:
    if layer not in PAIR_STARTS:
        raise ValueError(f"Layer {layer} does not start a paired DeltaNet worker")
    if output.exists():
        raise FileExistsError(output)
    post = _source(source, layer, "post.onnx")
    pre = _source(source, layer + 1, "pre.onnx")
    model = onnx.load(post)
    _join(model, onnx.load(pre))
    output.mkdir(parents=True)
    joined = output / "model.onnx"
    onnx.save(model, joined)
    del model

    metadata = {
        "layers": [layer, layer + 1],
        "rows": 1,
        "inputs": list(INPUTS),
        "outputs": OUTPUTS,
        "source_sha256": {str(path.relative_to(source)): digest(path) for path in (post, pre)},
        "onnx_sha256": digest(joined),
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if compile_w8:
        target = output / "w8a16"
        compile_graph(joined, target, tuple(INPUTS), OUTPUTS)
        artifacts = {name: digest(target / name) for name in GRAPH_FILES}
        (target / "sha256.json").write_text(json.dumps(artifacts, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Verified delta-two-graph directory")
    parser.add_argument("output", type=Path, help="Fresh output directory")
    parser.add_argument("--layer", type=int, choices=PAIR_STARTS, required=True)
    parser.add_argument("--compile", action="store_true", help="Build the single-core W8A16 graph")
    args = parser.parse_args()
    export_pair(args.source, args.output, args.layer, compile_w8=args.compile)


if __name__ == "__main__":
    main()
