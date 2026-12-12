"""Build the fixed-capacity OPT-350M floating-point graph for a single RK1828."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from tools.deploy.export.checkpoint import sha256
from tools.deploy.export.opt.checkpoint import load_checkpoint
from tools.deploy.export.opt.onnx_graph import decoder_model, full_model


def resident_cache(graph, capacity):
    """Publish complete FP16 KV tensors for alternate device buffers on successive steps."""
    # Right-align the consumed prefix. Shifting an unused slot out of the fixed window
    # leaves every valid KV row in chronological order for both prefill and decode.
    inputs = [p for p in graph.input if p.name != "kv_indices"]
    del graph.input[:]
    graph.input.extend(inputs)
    ports = {port.name: port for port in [*graph.input, *graph.output]}
    producers = {node.output[0]: node for node in graph.node}
    for name, value in (("kv_begin", 1), ("kv_end", capacity), ("kv_axis", 1)):
        graph.initializer.append(helper.make_tensor(name, TensorProto.INT64, [1], [value]))
    nodes = []
    for node in graph.node:
        if node.op_type != "ScatterND":
            nodes.append(node)
            continue
        past, _, update = node.input
        present = node.output[0]
        wide = producers[update]
        flattened = producers[wide.input[0]]
        if wide.op_type != "Cast" or flattened.op_type != "Reshape" or past not in ports:
            raise ValueError("unexpected OPT KV update producer")
        column = flattened.input[0]
        ports[past].type.tensor_type.elem_type = TensorProto.FLOAT16
        ports[present].type.tensor_type.elem_type = TensorProto.FLOAT16
        history = past + "_shifted"
        nodes.append(
            helper.make_node(
                "Slice", [past, "kv_begin", "kv_end", "kv_axis"], [history], name=history
            )
        )
        nodes.append(helper.make_node("Concat", [history, column], [present], axis=1, name=present))

    needed = {port.name for port in graph.output}
    live = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            live.append(node)
            needed.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(live))


def block_graph(graph, capacity, rows):
    """Evaluate multiple causal rows with one set of weights, including partial blocks."""
    # A committed cache advances by a complete block. For a partial tail the
    # runner keeps the old input bindings and replays the exact known tail.
    graph.input.append(
        helper.make_tensor_value_info("valid_rows", TensorProto.FLOAT16, [1, rows, 1])
    )
    for port in graph.input:
        if port.name in ("token", "position", "attention_mask"):
            port.type.tensor_type.shape.dim[0].dim_value = rows

    constants = {tensor.name: tensor for tensor in graph.initializer}
    constants["kv_begin"].int64_data[0] = rows
    nodes = []
    for node in graph.node:
        name = node.output[0]
        if node.op_type == "Concat" and ".present_" in name:
            masked = name + "_valid_block"
            nodes.append(helper.make_node("Mul", [node.input[1], "valid_rows"], [masked]))
            node.input[1] = masked
        if node.op_type == "Reshape":
            shape = constants[node.input[1]]
            if name.endswith((".query", "_column")):
                shape.CopyFrom(numpy_helper.from_array(np.array([rows, 16, 64], "i8"), shape.name))
                node.output[0] += "_row_major"
                nodes.extend(
                    (node, helper.make_node("Transpose", [node.output[0]], [name], perm=[1, 0, 2]))
                )
                continue
            if name.endswith((".flat_scores", ".probability")):
                dims = [16, rows, capacity]
            elif name.endswith(".attended"):
                ordered = name + "_row_major"
                nodes.append(
                    helper.make_node("Transpose", [node.input[0]], [ordered], perm=[1, 0, 2])
                )
                node.input[0] = ordered
                dims = [rows, 1024]
            else:
                raise ValueError(f"unexpected live block reshape {name}")
            shape.CopyFrom(numpy_helper.from_array(np.array(dims, "i8"), shape.name))
        if node.op_type == "Softmax":
            # ONNX opset 11 flattens dimensions starting at the specified axis.
            next(a for a in node.attribute if a.name == "axis").i = 2
        if name == "projected_hidden_product":
            selected = "last_hidden"
            index = "last_block_index"
            graph.initializer.append(helper.make_tensor(index, TensorProto.INT64, [1], [rows - 1]))
            nodes.append(helper.make_node("Gather", [node.input[0], index], [selected], axis=0))
            node.input[0] = selected
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)


def pointwise_ffn(graph):
    """Use ONNX 1x1 convolutions for the two row-wise projections of each OPT FFN."""
    weights = {tensor.name: tensor for tensor in graph.initializer}
    nodes = []
    for node in graph.node:
        name = node.output[0]
        if node.op_type != "Gemm" or not name.endswith((".fc1_product", ".fc2_product")):
            nodes.append(node)
            continue
        matrix = numpy_helper.to_array(weights[node.input[1]])
        outputs, inputs = matrix.shape
        # Preserve the checkpoint's [output, input] order and the following bias Add.
        for suffix, value in (
            ("_input_shape", np.array([1, inputs, -1, 1], "i8")),
            ("_output_shape", np.array([outputs, -1], "i8")),
            ("_filter", matrix[:, :, None, None]),
        ):
            graph.initializer.append(
                numpy_helper.from_array(np.ascontiguousarray(value), name + suffix)
            )
        nodes.extend(
            (
                helper.make_node("Transpose", [node.input[0]], [name + "_channels"], perm=[1, 0]),
                helper.make_node(
                    "Reshape", [name + "_channels", name + "_input_shape"], [name + "_spatial"]
                ),
                helper.make_node(
                    "Conv",
                    [name + "_spatial", name + "_filter"],
                    [name + "_mapped"],
                    kernel_shape=[1, 1],
                ),
                helper.make_node(
                    "Reshape", [name + "_mapped", name + "_output_shape"], [name + "_features"]
                ),
                helper.make_node("Transpose", [name + "_features"], [name], perm=[1, 0]),
            )
        )
    del graph.node[:]
    graph.node.extend(nodes)
    used = {value for node in nodes for value in node.input}
    constants = [tensor for tensor in graph.initializer if tensor.name in used]
    del graph.initializer[:]
    graph.initializer.extend(constants)


def compile_graph(model_path, input_attrs, output_attrs, cores):
    from rknn.api import RKNN

    compiler = RKNN(verbose=True)
    try:
        operations = (
            (
                "config",
                lambda: compiler.config(
                    target_platform="rk1828",
                    core_num=cores,
                    input_attrs=input_attrs,
                    output_attrs=output_attrs,
                ),
            ),
            ("load_onnx", lambda: compiler.load_onnx(model=str(model_path))),
            ("build", lambda: compiler.build(do_quantization=False)),
            ("export_rknn", lambda: compiler.export_rknn("model.rknn")),
        )
        for name, operation in operations:
            status = operation()
            if status != 0:
                raise RuntimeError(f"RKNN3 {name} failed with status {status}")
    finally:
        compiler.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--decoder-only",
        action="store_true",
        help="Compile only the first decoder for precision checks",
    )
    parser.add_argument("--capacity", type=int, choices=(64, 128, 256, 512), default=256)
    parser.add_argument("--rows", type=int, choices=(1, 4, 8, 16), default=1)
    parser.add_argument("--ffn", choices=("gemm", "conv1x1"), default="gemm")
    args = parser.parse_args()
    if args.decoder_only and (args.rows != 1 or args.ffn != "gemm"):
        parser.error("decoder diagnostics require one row and Gemm projections")
    path = Path("model.onnx")
    if any(
        Path(name).exists()
        for name in ("model.onnx", "model.rknn", "model.weight", "tmp", "manifest.json")
    ):
        parser.error("run in a new working directory")
    weights, source = load_checkpoint(args.checkpoint)
    builder = (
        decoder_model(weights, 0, args.capacity)
        if args.decoder_only
        else full_model(weights, args.capacity)
    )
    model = builder.model()
    # RKNN folds the following Add into two-input Gemm. beta is unused without C,
    # but zero would suppress the newly fused checkpoint bias in Toolkit 1.2.0.
    for node in model.graph.node:
        if node.op_type == "Gemm" and len(node.input) == 2:
            for attr in node.attribute:
                if attr.name == "beta":
                    attr.f = 1.0
    resident_cache(model.graph, args.capacity)
    if args.rows > 1:
        block_graph(model.graph, args.capacity, args.rows)
    if args.ffn == "conv1x1":
        pointwise_ffn(model.graph)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)

    def attributes(ports):
        return {
            port.name: {
                "dtype": str(helper.tensor_dtype_to_np_dtype(port.type.tensor_type.elem_type))
            }
            for port in ports
        }

    inputs, outputs = attributes(model.graph.input), attributes(model.graph.output)
    del model, builder, weights
    cores = 1 if args.decoder_only else 8
    compile_graph(path.resolve(), inputs, outputs, cores)
    manifest = {
        "model": source["repo_id"],
        "revision": source["revision"],
        "checkpoint_sha256": source["source_sha256"],
        "scope": "decoder-0" if args.decoder_only else "full-model",
        "capacity": args.capacity,
        "rows": args.rows,
        "ffn": args.ffn,
        "cores": cores,
        "cache_dtype": "float16",
        "quantized": False,
        "kv_order": "right-aligned",
        "generation_policy": "greedy",
        "toolkit": version("rknn3-toolkit"),
        "sha256": {
            name: sha256(Path(name)) for name in ("model.onnx", "model.rknn", "model.weight")
        },
    }
    Path("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
