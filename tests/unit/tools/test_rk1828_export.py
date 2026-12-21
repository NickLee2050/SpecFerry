"""Offline graph, packaging and reference contracts. No vendor SDK or devices required."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import onnx
from onnx import TensorProto, helper

from tools.deploy.export.rk1828.common.artifacts import GRAPH_FILES, digest
from tools.deploy.export.rk1828.common.compiler import compile_onnx, fp16_ports
from tools.deploy.export.rk1828.common.graph import compile_typed
from tools.deploy.export.rk1828.common.placement import MIB, place
from tools.deploy.export.rk1828.gemma4.package import pack as pack_gemma
from tools.deploy.export.rk1828.qwen4.context import stage_upgrade
from tools.deploy.export.rk1828.qwen4.layout import (
    ATTENTION_LAYERS,
    CHECKPOINT_REVISION,
    INPUT_ASSETS,
    LAYERS,
    ROTARY_ASSETS,
    ROTARY_WIDTH,
    package_header,
)
from tools.deploy.export.rk1828.qwen4.reference import load_requests, output_limit
from tools.deploy.export.rk1828.qwen35.context import context_axes, convert, widen


def decoder():
    def port(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape)

    inputs = [port("mask", [1, 1, 128]), port("slot", [1, 128, 1]), port("state", [16, 128, 128])]
    outputs = []
    nodes = []
    for index in range(3, 24, 4):
        for field in ("key", "value"):
            source = f"L{index}_past_{field}"
            target = f"L{index}_present_{field}"
            inputs.append(port(source, [2, 128, 256]))
            outputs.append(port(target, [2, 128, 256]))
            nodes.append(helper.make_node("Identity", [source], [target]))
    return helper.make_model(helper.make_graph(nodes, "decoder", inputs, outputs))


def write_json(path, data):
    path.write_text(json.dumps(data) + "\n")


def stage_fixture(root):
    """Construct a small C128 manifest and a set of replacement C512 cores."""
    base = root / "base"
    inputs = root / "inputs"
    cores = root / "attention"
    inputs.mkdir()
    metadata = {"checkpoint_revision": CHECKPOINT_REVISION, "capacity": 128}
    weight_bytes = {str(i): 0 for i in range(4)}
    rows = ["specferry-qwen4-c128-v1\tW8A16"]
    for index in range(LAYERS):
        device = str(index // 10)
        if index not in ATTENTION_LAYERS:
            rows.append(f"delta\t{device}\tpre\tpost\thost")
            continue
        name = f"layer-{index:02}"
        rows.append(f"attention\t{device}\tpre\t{name}/core\tpost")
        old = base / name / "core"
        new = cores / name / "w8a16/core"
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        for filename in GRAPH_FILES:
            (old / filename).write_bytes(b"old")
            (new / filename).write_bytes(b"longer")
        weight_bytes[device] += 3
        write_json(new / "sha256.json", {file: digest(new / file) for file in GRAPH_FILES})
        write_json(cores / name / "manifest.json", dict(metadata, layer=index, capacity=512))
    (base / "package.tsv").write_text("\n".join([*rows, "ple", "output"]) + "\n")
    write_json(
        base / "package.json",
        dict(metadata, decoder_precision="W8A16", device_weight_bytes=weight_bytes),
    )
    old_inputs = base / "input-assets"
    old_inputs.mkdir()
    assets = {}
    for capacity, folder in [(128, old_inputs), (512, inputs)]:
        for name in INPUT_ASSETS:
            if name in ROTARY_ASSETS:
                content = bytes(2 * capacity * ROTARY_WIDTH)
            elif capacity == 128:
                content = b"retained"
            else:
                continue
            (folder / name).write_bytes(content)
            assets[name] = {"sha256": digest(folder / name), "bytes": len(content)}
        write_json(
            folder / "assets.json",
            dict(metadata, capacity=capacity, assets=assets, checkpoint_shards={}),
        )
    sums = [f"{digest(p)}  {p.relative_to(base)}\n" for p in base.rglob("*") if p.is_file()]
    (base / "SHA256SUMS").write_text("".join(sums))
    return base, cores, inputs


class ExportTest(unittest.TestCase):
    def test_large_gemma_placement_is_opt_in(self):
        costs = [{"global": 546 * MIB, **{f"local-{i}": 495 * MIB for i in range(7)}}]
        with self.assertRaises(ValueError):
            place(costs)
        _, usage = place(costs, core_mib=550, card_mib=4800)
        self.assertEqual(max(usage[0]), 546 * MIB)
        costs[0]["head"] = 194 * MIB
        with self.assertRaises(ValueError):
            place(costs, core_mib=550, card_mib=4800)

    def test_gemma_precision_requires_matching_graphs(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            with self.assertRaisesRegex(ValueError, "Higher precision"):
                pack_gemma(path, path, variant="12b", capacity=128, precision="w6a16")
            (path / "layer-00").mkdir()
            write_json(
                path / "layer-00/layer.json",
                dict(model="gemma4_text", precision="w4a16", cores=1, fixture=False),
            )
            with self.assertRaisesRegex(ValueError, "Unexpected Gemma graph"):
                pack_gemma(path, path, variant="14b-a4b", capacity=512, precision="w8a16")
            with self.assertRaisesRegex(ValueError, "Unexpected Gemma graph"):
                pack_gemma(path, path, variant="12b", capacity=512, precision="w6a16")

    def test_output_budget_includes_first_prediction(self):
        self.assertEqual(output_limit(512, 512, 16), 1)
        self.assertEqual(output_limit(496, 512, 128), 17)
        self.assertEqual(output_limit(384, 512, 128), 128)
        with self.assertRaises(ValueError):
            output_limit(513, 512, 16)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_change_exact_qwen35_context_axes(self):
        model = decoder()
        source = self.root / "source.onnx"
        output = self.root / "target.onnx"
        onnx.save(model, source)
        convert(source, output, 512)
        self.assertEqual(onnx.load(source), model)
        expanded = onnx.load(output)
        self.assertEqual(len(context_axes(expanded, 512)), 26)
        self.assertEqual(expanded.graph.input[2], model.graph.input[2])
        with self.assertRaises(FileExistsError):
            convert(source, output, 512)
        for capacity in (1024, 2048):
            expanded = decoder()
            widen(expanded, capacity)
            self.assertEqual(len(context_axes(expanded, capacity)), 26)

    def test_reject_incomplete_or_mismatched_qwen35(self):
        model = decoder()
        model.graph.output[-1].type.tensor_type.elem_type = TensorProto.FLOAT
        with self.assertRaisesRegex(ValueError, "L23_present_value"):
            widen(model, 512)
        del model.graph.output[-1]
        with self.assertRaisesRegex(ValueError, "Missing present"):
            widen(model, 512)
        self.assertEqual(model.graph.input[0].type.tensor_type.shape.dim[2].dim_value, 128)

    def test_compile_typed_keeps_mixed_state(self):
        model = decoder()
        model.graph.input[2].type.tensor_type.elem_type = TensorProto.FLOAT
        for name in GRAPH_FILES:
            (self.root / name).write_bytes(b"payload")
        with patch("tools.deploy.export.rk1828.common.graph.compile_onnx") as compiler:
            compile_typed(self.root / "model.onnx", model.graph, self.root, 1, "w6a16")
        options = compiler.call_args.kwargs
        self.assertEqual(options["inputs"]["state"], {"dtype": "float32"})
        self.assertEqual(options["inputs"]["mask"], {"dtype": "float16"})
        self.assertEqual(options["precision"], "w6a16")
        self.assertEqual(set(json.loads((self.root / "sha256.json").read_text())), set(GRAPH_FILES))

    def test_compiler_calls_and_cleanup(self):
        source = self.root / "model.onnx"
        source.touch()
        compiler = Mock()
        compiler.config.return_value = 0
        compiler.load_onnx.return_value = 0
        compiler.build.return_value = 0
        compiler.export_rknn.return_value = 0
        api = Mock()
        api.RKNN.return_value = compiler
        attrs = dict(inputs=fp16_ports(("x",)), outputs=fp16_ports(("y",)), cores=4)
        original = Path.cwd()
        with patch.dict(sys.modules, {"rknn.api": api}):
            compile_onnx(source, self.root, **attrs, precision="w6a16")
            self.assertEqual(compiler.config.call_args.kwargs["quantized_method"], "group32")
            compiler.build.assert_called_once_with(do_quantization=True)
            compiler.build.return_value = -1
            with self.assertRaisesRegex(RuntimeError, "build"):
                compile_onnx(source, self.root, **attrs)
            compiler.build.assert_called_with(do_quantization=False)
            compiler.export_rknn.assert_called_once()
            self.assertEqual(compiler.release.call_count, 2)
        self.assertEqual(original, Path.cwd())

    def test_context_upgrade_preserves_base_and_manifest(self):
        base, cores, inputs = stage_fixture(self.root)
        target = self.root / "patch"
        stage_upgrade(base, cores, inputs, target)
        self.assertEqual(
            (base / "package.tsv").read_text().splitlines()[0].split("\t"),
            package_header("W8A16", 128),
        )
        self.assertEqual(
            (target / "package.tsv").read_text().splitlines()[0], "specferry-qwen4-v2\tW8A16\t512"
        )
        self.assertFalse((target / "input-assets/token-embedding.bf16").exists())
        self.assertEqual(
            sum(json.loads((target / "package.json").read_text())["device_weight_bytes"].values()),
            60,
        )
        for line in (target / "SHA256SUMS").read_text().splitlines():
            checksum, name = line.split("  ", 1)
            source = target if (target / name).exists() else base
            self.assertEqual(digest(source / name), checksum)
        with self.assertRaises(FileExistsError):
            stage_upgrade(base, cores, inputs, target)
        for capacity in (1024, 2048):
            self.assertEqual(package_header("W4A16", capacity)[-1], str(capacity))
        with self.assertRaises(ValueError):
            package_header("W4A16", 4096)
        (cores / "layer-03/w8a16/core/model.rknn").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "checksum"):
            stage_upgrade(base, cores, inputs, self.root / "broken")
        self.assertFalse((self.root / "broken").exists())

    def test_shared_ids_use_matching_text_and_keep_original_segmentation(self):
        workload = self.root / "workload.json"
        token_file = self.root / "all.ids"
        write_json(workload, {"one": "first", "two": "second"})
        token_file.write_text("1 2\n")
        tokenizer = Mock()
        tokenizer.decode.return_value = "second"
        tokenizer.encode.return_value = [7]
        requests, checks = load_requests(tokenizer, workload, token_file)
        self.assertEqual(requests, {"two": [1, 2]})
        self.assertFalse(checks["two"]["same_ids"])
        tokenizer.decode.return_value = "unexpected"
        with self.assertRaisesRegex(ValueError, "unknown"):
            load_requests(tokenizer, workload, token_file)


if __name__ == "__main__":
    unittest.main()
