"""Offline graph export and reference contracts. No vendor SDK or devices required."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import onnx
from onnx import TensorProto, helper

from tools.deploy.export.rk1828.common.artifacts import GRAPH_FILES
from tools.deploy.export.rk1828.common.compiler import compile_onnx, fp16_ports
from tools.deploy.export.rk1828.common.graph import compile_typed
from tools.deploy.export.rk1828.qwen35.context import context_axes, convert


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


class ExportTest(unittest.TestCase):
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
            dest = self.root / f"extended-{capacity}.onnx"
            convert(source, dest, capacity)
            expanded = onnx.load(dest)
            self.assertEqual(len(context_axes(expanded, capacity)), 26)

    def test_reject_incomplete_or_mismatched_qwen35(self):
        model = decoder()
        model.graph.output[-1].type.tensor_type.elem_type = TensorProto.FLOAT
        source, dest = self.root / "bad.onnx", self.root / "invalid.onnx"
        onnx.save(model, source)
        with self.assertRaisesRegex(ValueError, "L23_present_value"):
            convert(source, dest, 512)
        self.assertFalse(dest.exists())
        del model.graph.output[-1]
        onnx.save(model, source)
        with self.assertRaisesRegex(ValueError, "Missing present"):
            convert(source, dest, 512)
        self.assertFalse(dest.exists())
        self.assertEqual(onnx.load(source), model)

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


if __name__ == "__main__":
    unittest.main()
