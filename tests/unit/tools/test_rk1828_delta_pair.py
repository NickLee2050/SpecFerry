"""CPU contracts for joining two Qwen4 DeltaNet graphs without vendor libraries."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

from tools.deploy.export.rk1828.common.artifacts import GRAPH_FILES, digest
from tools.deploy.export.rk1828.qwen4.delta_pair import export_pair


class exUnifiedMoE(OpRun):
    """Use an identity expert to isolate wiring from the vendor's router arithmetic."""

    op_domain = "rknn"

    def _run(self, row, **kwargs):
        return (row,)


def port(name, width):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1, width])


def residual():
    inputs = [port("delta", 4096), port("hidden", 8192), port("attn_scales", 4)]
    nodes = [
        helper.make_node("Concat", ["delta", "delta"], ["update"], axis=2),
        helper.make_node("Add", ["hidden", "update"], ["row"]),
        helper.make_node(
            "exUnifiedMoE",
            ["row"],
            ["output"],
            domain="rknn",
            n_routed_experts=48,
            num_experts_per_token=8,
        ),
    ]
    graph = helper.make_graph(nodes, "post", inputs, [port("output", 8192)])
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 19), helper.make_opsetid("rknn", 1)]
    )


def projection():
    # Also consume the new scales inside this graph. If the join renames only
    # their producer, this node will silently use the previous layer's scales.
    constants = [
        numpy_helper.from_array(np.array([value], np.int64), name)
        for name, value in [("start", 0), ("axis", 2), ("streams", 4), ("width", 12352)]
    ]
    nodes = [
        helper.make_node("Slice", ["hidden", "start", "streams", "axis"], ["attn_scales"]),
        helper.make_node("Concat", ["hidden", "attn_scales", "hidden"], ["packed"], axis=2),
        helper.make_node("Slice", ["packed", "start", "width", "axis"], ["projection"]),
    ]
    outputs = [port("projection", 12352), port("attn_scales", 4)]
    graph = helper.make_graph(nodes, "pre", [port("hidden", 8192)], outputs, constants)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])


class DeltaPairTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.target = self.root / "joined"
        self.post = self.root / "layer-04/post.onnx"
        self.pre = self.root / "layer-05/pre.onnx"
        for index, path, model in ((4, self.post, residual()), (5, self.pre, projection())):
            path.parent.mkdir()
            onnx.save(model, path)
            report = {"layer": index, "verified_checkpoint": True}
            path.with_name("compiled.json").write_text(json.dumps(report))

    def test_matches_separate_graphs_with_independent_scales(self):
        inputs = {
            "delta": np.ones((1, 1, 4096), dtype=np.float32),
            "hidden": np.arange(8192, dtype=np.float32).reshape(1, 1, -1),
            "attn_scales": np.full((1, 1, 4), -7, dtype=np.float32),
        }
        post = ReferenceEvaluator(onnx.load(self.post), new_ops=[exUnifiedMoE])
        pre = ReferenceEvaluator(onnx.load(self.pre))
        (row,) = post.run(None, inputs)
        expected = [row, *pre.run(None, {"hidden": row})]
        export_pair(self.root, self.target, 4)
        joined = onnx.load(self.target / "model.onnx")
        names = [p.name for p in joined.graph.output]
        self.assertEqual(names, ["output", "projection", "next_attn_scales"])
        actual = ReferenceEvaluator(joined, new_ops=[exUnifiedMoE]).run(None, inputs)
        for found, wanted in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(found, wanted)
        self.assertFalse((self.target / "w8a16").exists())
        with self.assertRaises(FileExistsError):
            export_pair(self.root, self.target, 4)

    def test_reject_wrong_pair_and_unverified_source(self):
        for layer in (0, 1, 2, 3, 39):
            with self.subTest(layer=layer), self.assertRaisesRegex(ValueError, "paired"):
                export_pair(self.root, self.target, layer)
        report = self.pre.with_name("compiled.json")
        for layer, verified in ((5, False), (6, True)):
            report.write_text(json.dumps({"layer": layer, "verified_checkpoint": verified}))
            with self.assertRaisesRegex(ValueError, "layer 5"):
                export_pair(self.root, self.target, 4)
        self.assertFalse(self.target.exists())

    def test_reject_unsupported_sources(self):
        wide = projection()
        wide.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 8
        older = projection()
        older.opset_import[0].version = 18
        for wrong, message in ((wide, "M1"), (older, "versions")):
            onnx.save(wrong, self.pre)
            with self.assertRaisesRegex(ValueError, message):
                export_pair(self.root, self.target, 4)
        onnx.save(projection(), self.pre)
        post = residual()
        router = post.graph.node[-1]
        next(a for a in router.attribute if a.name == "num_experts_per_token").i = 4
        onnx.save(post, self.post)
        with self.assertRaisesRegex(ValueError, "experts"):
            export_pair(self.root, self.target, 4)

    @patch("tools.deploy.export.rk1828.qwen4_delta_prefill.compile_onnx")
    def test_w8_build_contract(self, compiler):
        target = self.target / "w8a16"

        def emit_payloads(source, output, **kwargs):
            self.assertEqual(source, self.target / "model.onnx")
            self.assertEqual(output, target)
            for name in GRAPH_FILES:
                (output / name).write_text(name)

        compiler.side_effect = emit_payloads
        export_pair(self.root, self.target, 4, compile_w8=True)
        compiler.assert_called_once()
        options = compiler.call_args.kwargs
        self.assertEqual(options["precision"], "w8a16")
        self.assertEqual(options["cores"], 1)
        self.assertFalse(options["enable_moe_tc"])
        self.assertEqual(tuple(options["inputs"]), ("delta", "hidden", "attn_scales"))
        self.assertEqual(tuple(options["outputs"]), ("output", "projection", "next_attn_scales"))
        for side in ("inputs", "outputs"):
            self.assertTrue(all(v["dtype"] == "float16" for v in options[side].values()))
        checksums = json.loads((target / "sha256.json").read_text())
        self.assertEqual(checksums, {name: digest(target / name) for name in GRAPH_FILES})
