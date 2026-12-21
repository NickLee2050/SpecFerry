"""Export diagnostic C512 attention graphs for Qwen4.

The final four columns are scratch space. A per-query mask admits occupied
history and a causal prefix of these columns. The host must commit the new
KV rows before running another block. Use the single-row path for the tail.

Use --rows 1 for a separate Decode graph with only the new KV row returned.
Optionally join the original layer's input mixer and residual/MoE graphs.
This is a separate execution contract from a packaged single-row core.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper, version_converter

from ..common.artifacts import GRAPH_FILES, digest
from ..common.compiler import compile_onnx, fp16_ports
from .layout import ATTENTION_LAYERS, CHECKPOINT_REVISION, HIDDEN, ROTARY_WIDTH

ROWS = 4
CAPACITY = 512
HISTORY = CAPACITY - ROWS
HEADS = 2
HEAD_WIDTH = 256


def causal_mask(occupied: int) -> torch.Tensor:
    if not 0 <= occupied <= HISTORY:
        raise ValueError("Insufficient room for four causal attention rows")
    mask = torch.full((1, 1, ROWS, CAPACITY), -10000.0)
    mask[..., :occupied] = 0
    mask[..., HISTORY:] = torch.triu(mask[..., HISTORY:], diagonal=1)
    return mask


def check_serial(step, rotary, generator, occupied: int):
    """Compare one block with four calls using the original M1 scratch slot."""
    hidden = torch.randn(1, ROWS, HIDDEN, generator=generator) * 0.12
    positions = torch.arange(occupied, occupied + ROWS)[None, None]
    cos, sin = rotary(hidden, positions)
    past = [
        torch.randn(1, HEADS, HISTORY, HEAD_WIDTH, generator=generator) * 0.12 for _ in range(2)
    ]
    for tensor in past:
        tensor[:, :, occupied:].zero_()
    inputs = hidden, cos, sin, *past, causal_mask(occupied)
    output, keys, values = step(*inputs)
    previous = [torch.nn.functional.pad(tensor, (0, 0, 0, ROWS - 1)) for tensor in past]
    outputs = []
    for row in range(ROWS):
        mask = torch.zeros(1, 1, 1, CAPACITY)
        mask[..., occupied + row : -1] = -10000.0
        current = (tensor[:, row : row + 1] for tensor in inputs[:3])
        result, *returned = step(*current, *previous, mask)
        outputs.append(result)
        for cache, new, full in zip(previous, returned, (keys, values), strict=True):
            torch.testing.assert_close(new[:, :, -1], full[:, :, HISTORY + row], rtol=0, atol=3e-5)
            if occupied + row < CAPACITY - 1:
                cache[:, :, occupied + row] = new[:, :, -1]
    serial = torch.cat(outputs, dim=1)
    torch.testing.assert_close(output, serial, rtol=0, atol=3e-5)

    changed = hidden.clone()
    changed[:, -1] *= -2
    perturbed = step(changed, *inputs[1:])[0]
    torch.testing.assert_close(output[:, :-1], perturbed[:, :-1], rtol=0, atol=0)
    return inputs, float((output - serial).abs().max())


def expose_new_rows(graph: onnx.GraphProto, rows: int) -> None:
    """Return the current rows directly without slicing materialized history."""
    for name, past in (("present_k", "past_k"), ("present_v", "past_v")):
        (port,) = (port for port in graph.output if port.name == name)
        (concat,) = (node for node in graph.node if name in node.output)
        axes = [attr.i for attr in concat.attribute if attr.name == "axis"]
        if (
            concat.op_type != "Concat"
            or axes != [2]
            or list(concat.input[:1]) != [past]
            or len(concat.input) != 2
        ):
            raise ValueError(f"Unexpected KV append operation for {name}")
        current = concat.input[1]
        for node in graph.node:
            for fields in (node.input, node.output):
                for index, value in enumerate(fields):
                    if value == current:
                        fields[index] = name
                    elif value == name:
                        fields[index] = name + "_full"
        port.type.tensor_type.shape.dim[2].dim_value = rows
    del graph.value_info[:]


def expand_rotary(graph: onnx.GraphProto) -> None:
    """Expand the two rotate-half expressions from the pinned attention export.

    On layer 7, observed RK1828 W8A16 M4 key rows were consistent with
    unit cosine even at nonzero positions. This comparison cannot identify
    the internal cause. Separate the two products before joining halves.
    Keep the original M1 rotary graph for the one-row control.
    """
    nodes = {name: node for node in graph.node for name in node.output}
    replacements = {}
    removed = set()
    angles = None
    for add in graph.node:
        if add.op_type != "Add":
            continue
        terms = [nodes.get(port) for port in add.input]
        if any(term is None or term.op_type != "Mul" for term in terms):
            continue
        direct, rotated = terms
        concat = nodes.get(rotated.input[0])
        if concat is None or concat.op_type != "Concat" or len(concat.input) != 2:
            continue
        negative = nodes.get(concat.input[0])
        if negative is None or negative.op_type != "Neg":
            continue
        left, right = concat.input[1], negative.input[0]
        if any(
            nodes[part].op_type != "Slice" or nodes[part].input[0] != direct.input[0]
            for part in (left, right)
        ):
            raise ValueError("Expected two halves of the same rotary input")
        coefficients = direct.input[1], rotated.input[1]
        if tuple(nodes[name].input[0] for name in coefficients) != ("cos", "sin"):
            raise ValueError("Unknown rotary table inputs")
        prefix = f"rotary_{len(replacements)}"
        operations = []

        def emit(op, inputs, outputs, **attributes):
            operations.append(
                helper.make_node(
                    op, inputs, outputs, name=f"{prefix}_{len(operations)}", **attributes
                )
            )

        if angles is None:
            angles = coefficients
            for tag, port in zip(("cos", "sin"), angles, strict=True):
                emit("Split", [port, "rope_half_widths"], [tag + "_lower", tag + "_upper"], axis=3)
        elif angles != coefficients:
            raise ValueError("Q and K rotary tables must agree")
        emit("Mul", [left, "cos_lower"], [prefix + "_ac"])
        emit("Mul", [right, "sin_lower"], [prefix + "_bs"])
        emit("Sub", [prefix + "_ac", prefix + "_bs"], [prefix + "_lower"])
        emit("Mul", [right, "cos_upper"], [prefix + "_bc"])
        emit("Mul", [left, "sin_upper"], [prefix + "_as"])
        emit("Add", [prefix + "_bc", prefix + "_as"], [prefix + "_upper"])
        emit("Concat", [prefix + "_lower", prefix + "_upper"], [add.output[0]], axis=3)
        replacements[add.output[0]] = operations
        removed.update(node.output[0] for node in (direct, rotated, negative, concat))
    if len(replacements) != 2:
        raise ValueError("Expected both Q and K rotary operations")
    halves = np.array([ROTARY_WIDTH // 2] * 2, dtype=np.int64)
    graph.initializer.append(numpy_helper.from_array(halves, "rope_half_widths"))
    rewritten = []
    for node in graph.node:
        if node.output[0] not in removed:
            rewritten.extend(replacements.get(node.output[0], [node]))
    del graph.node[:]
    graph.node.extend(rewritten)


@torch.no_grad()
def export_block(checkpoint: Path, index: int, target: Path) -> dict[int, float]:
    # The pinned Transformers overlay is required only for checkpoint execution.
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

    from .attention import INPUTS, OUTPUTS, AttentionStep, load_attention

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    config._attn_implementation = "eager"
    if (
        index not in ATTENTION_LAYERS
        or config.layer_types[index] not in ("full_attention", "indexed_attention")
        or config.hidden_size != HIDDEN
        or config.num_key_value_heads != HEADS
        or config.head_dim != HEAD_WIDTH
        or config.indexer_budget < CAPACITY
    ):
        raise ValueError("Unsupported Qwen4 attention geometry or capacity")
    step = AttentionStep(load_attention(checkpoint, config, index)).eval()
    rotary = Qwen4MoeTextRotaryEmbedding(config)
    generator = torch.Generator().manual_seed(3617 + index)
    errors = {}
    for prefix in (0, 96, HISTORY):
        inputs, errors[prefix] = check_serial(step, rotary, generator, prefix)
    torch.onnx.export(
        step,
        inputs,
        str(target),
        input_names=list(INPUTS),
        output_names=list(OUTPUTS),
        opset_version=17,
        dynamo=False,
    )
    model = onnx.load(target)
    expose_new_rows(model.graph, ROWS)
    expand_rotary(model.graph)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    return errors


def export_step(checkpoint: Path, index: int, target: Path) -> dict[str, float]:
    """Preserve the validated M1 graph through the final KV append."""
    from .attention import export_core

    control = target.parent / "single-row"
    source = export_core(checkpoint, control, index, CAPACITY)
    model = onnx.load(source)
    expose_new_rows(model.graph, 1)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    return json.loads((control / "manifest.json").read_text())["max_abs_vs_reference_by_prefix"]


def resize_mixer(source: Path, rows: int, shapes: dict[str, list[int]]) -> onnx.ModelProto:
    model = onnx.load(source)
    graph = model.graph
    del graph.value_info[:]
    for port in (*graph.input, *graph.output):
        dims = port.type.tensor_type.shape.dim
        if len(dims) != 3 or dims[0].dim_value != 1 or dims[1].dim_value != 1:
            raise ValueError(f"Expected a single-row mixer port for {port.name}")
        dims[1].dim_value = rows
    expected = shapes.copy()
    for tensor in graph.initializer:
        if tensor.name in expected:
            shape = numpy_helper.to_array(tensor).copy()
            if shape.tolist() != expected.pop(tensor.name):
                raise ValueError(f"Unexpected mixer shape for {tensor.name}")
            shape[1] = rows
            tensor.CopyFrom(numpy_helper.from_array(shape, tensor.name))
    if expected:
        raise ValueError(f"Missing mixer shapes {list(expected)}")
    return model


def join_mixers(
    index: int, rows: int, before: Path, source: Path, after: Path, target: Path
) -> None:
    pre = resize_mixer(
        before, rows, {"attn_row_shape": [1, 1, 8192], "attn_lane_shape": [1, 1, 4, HIDDEN]}
    )
    core = version_converter.convert_version(onnx.load(source), 19)
    post = resize_mixer(
        after,
        rows,
        {
            "after_attn_row_shape": [1, 1, 8192],
            "mlp_row_shape": [1, 1, 8192],
            "mlp_lane_shape": [1, 1, 4, HIDDEN],
            "output_row_shape": [1, 1, 8192],
        },
    )
    graph = post.graph
    if (
        [port.name for port in pre.graph.input] != ["hidden"]
        or [port.name for port in pre.graph.output] != ["input", "attn_scales"]
        or [port.name for port in graph.input] != ["attention", "hidden", "attn_scales"]
        or [port.name for port in graph.output] != ["output"]
        or core.graph.input[0].name != "hidden"
        or core.graph.output[0].name != "attention"
    ):
        raise ValueError("Unexpected Qwen4 mixer ports")
    (routed,) = (node for node in graph.node if node.op_type == "exUnifiedMoE")
    attrs = {attr.name: attr.i for attr in routed.attribute}
    if attrs.get("n_routed_experts") != 48 or attrs.get("num_experts_per_token") != 8:
        raise ValueError("Expected the original top-eight router with 48 experts")
    for node in core.graph.node:
        for offset, port in enumerate(node.input):
            if port == "hidden":
                node.input[offset] = "input"
    # The residual still consumes the original hidden input. Keep the two
    # mixer reductions and the shared expert in their original order.
    graph.name = f"Qwen4Layer{index:02}CausalM{rows}"
    del graph.input[:]
    graph.input.extend([pre.graph.input[0], *core.graph.input[1:]])
    graph.output.extend(core.graph.output[1:])
    graph.initializer.extend(pre.graph.initializer)
    graph.initializer.extend(core.graph.initializer)
    residual = list(graph.node)
    del graph.node[:]
    graph.node.extend([*pre.graph.node, *core.graph.node, *residual])
    onnx.checker.check_model(post, full_check=True)
    onnx.save(post, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, choices=ATTENTION_LAYERS, required=True)
    parser.add_argument("--rows", type=int, choices=(1, ROWS), default=ROWS)
    parser.add_argument(
        "--mixers", type=Path, help="Matching layer-NN directory with pre-source and post-source"
    )
    parser.add_argument(
        "--compile", action="store_true", help="Build the selected single-core W8A16 graph"
    )
    args = parser.parse_args()
    if args.mixers and args.mixers.name.split("-")[:2] != ["layer", f"{args.layer:02}"]:
        parser.error("Mixer layer number does not match the requested attention layer")
    args.output.mkdir(parents=True)
    core = args.output / "core.onnx"
    if args.rows == 1:
        errors = export_step(args.checkpoint, args.layer, core)
    else:
        errors = export_block(args.checkpoint, args.layer, core)
    sources = {core.name: digest(core)}
    source = core
    if args.mixers:
        pre = args.mixers / "pre-source/pre.onnx"
        post = args.mixers / "post-source/post.onnx"
        source = args.output / "joined.onnx"
        join_mixers(args.layer, args.rows, pre, core, post, source)
        sources.update({path.name: digest(path) for path in (pre, post, source)})
    metadata = dict(
        checkpoint_revision=CHECKPOINT_REVISION,
        layer=args.layer,
        rows=args.rows,
        capacity=CAPACITY,
        source=source.name,
        source_sha256=sources,
        core_reference="checkpoint" if args.rows == 1 else "serial_attention",
        core_max_abs_by_prefix=errors,
    )
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.compile:
        from .attention import INPUTS, OUTPUTS

        target = args.output / "w8a16"
        target.mkdir()
        outputs = ("output", *OUTPUTS[1:]) if args.mixers else OUTPUTS
        compile_onnx(
            source,
            target,
            inputs=fp16_ports(INPUTS),
            outputs=fp16_ports(outputs),
            cores=1,
            precision="w8a16",
            enable_moe_tc=False if args.mixers else None,
        )
        artifacts = {name: digest(target / name) for name in GRAPH_FILES}
        (target / "sha256.json").write_text(json.dumps(artifacts, indent=2) + "\n")


if __name__ == "__main__":
    main()
