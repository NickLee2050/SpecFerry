"""CPU-only contracts for the diagnostic multi-row Qwen4 attention graph."""

import unittest

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from tools.deploy.export.rk1828.qwen4.causal_attention import (
    CAPACITY,
    HISTORY,
    ROWS,
    causal_mask,
    expand_rotary,
    expose_new_rows,
)


def graph_with_append(rows=ROWS, axis=2):
    inputs, nodes, outputs = [], [], []
    for kind in ("k", "v"):
        past, projected, present = f"past_{kind}", f"current_{kind}", f"present_{kind}"
        for name, count in ((past, CAPACITY - rows), (projected, rows)):
            inputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2, count, 8]))
        nodes.append(helper.make_node("Identity", [projected], [f"projected_{kind}"]))
        nodes.append(helper.make_node("Concat", [past, f"projected_{kind}"], [present], axis=axis))
        nodes.append(helper.make_node("Identity", [present], [f"internal_{kind}"]))
        outputs.append(
            helper.make_tensor_value_info(present, TensorProto.FLOAT, [1, 2, CAPACITY, 8])
        )
    return helper.make_graph(nodes, "cache", inputs, outputs)


def graph_with_rotations():
    def port(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    nodes, inputs, outputs = [], [], []
    constants = [
        numpy_helper.from_array(np.array([value], dtype=np.int64), name)
        for value, name in [(0, "start"), (32, "middle"), (64, "end"), (3, "axis"), (1, "new_axis")]
    ]
    for name in ("cos", "sin"):
        inputs.append(port(name, [1, ROWS, 64]))
        nodes.append(helper.make_node("Unsqueeze", [name, "new_axis"], [name + "_table"]))
    for name in ("q", "k"):
        inputs.append(port(name, [1, 2, ROWS, 64]))
        outputs.append(port(name + "_output", [1, 2, ROWS, 64]))
        nodes.extend(
            [
                helper.make_node("Slice", [name, "start", "middle", "axis"], [name + "_lower"]),
                helper.make_node("Slice", [name, "middle", "end", "axis"], [name + "_upper"]),
                helper.make_node("Neg", [name + "_upper"], [name + "_negative"]),
                helper.make_node(
                    "Concat", [name + "_negative", name + "_lower"], [name + "_cross"], axis=-1
                ),
                helper.make_node("Mul", [name, "cos_table"], [name + "_cos"]),
                helper.make_node("Mul", [name + "_cross", "sin_table"], [name + "_sin"]),
                helper.make_node("Add", [name + "_cos", name + "_sin"], [name + "_output"]),
            ]
        )
    graph = helper.make_graph(nodes, "rotary", inputs, outputs, initializer=constants)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


class CausalAttentionTest(unittest.TestCase):
    def test_split_rotary_preserves_both_outputs_with_row_specific_angles(self):
        model = graph_with_rotations()
        generator = np.random.default_rng(13)
        angles = generator.standard_normal((1, ROWS, 64), dtype=np.float32)
        inputs = dict(
            cos=np.cos(angles),
            sin=np.sin(angles),
            q=generator.standard_normal((1, 2, ROWS, 64), dtype=np.float32),
            k=generator.standard_normal((1, 2, ROWS, 64), dtype=np.float32),
        )
        expected = ReferenceEvaluator(model).run(None, inputs)
        expand_rotary(model.graph)
        onnx.checker.check_model(model, full_check=True)
        actual = ReferenceEvaluator(model).run(None, inputs)
        for result, truth in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(result, truth)

    def test_all_queries_see_past_and_only_their_own_prefix(self):
        for occupied in (0, 1, 96, HISTORY):
            mask = causal_mask(occupied)
            self.assertEqual(tuple(mask.shape), (1, 1, ROWS, CAPACITY))
            for row in range(ROWS):
                actual = mask[0, 0, row]
                visible = list(range(occupied)) + list(range(HISTORY, HISTORY + row + 1))
                self.assertEqual(torch.where(actual == 0)[0].tolist(), visible)
                self.assertTrue(torch.all(actual[actual != 0] == -10000))
        for occupied in (-1, HISTORY + 1):
            with self.assertRaises(ValueError):
                causal_mask(occupied)

    def test_return_new_rows_and_preserve_dense_attention_inputs(self):
        for rows in (1, ROWS):
            graph = graph_with_append(rows)
            expose_new_rows(graph, rows)
            onnx.checker.check_model(helper.make_model(graph), full_check=True)
            for index, kind in enumerate(("k", "v")):
                node, concat, consumer = graph.node[index * 3 : index * 3 + 3]
                name = f"present_{kind}"
                self.assertEqual(node.output[0], name)
                self.assertEqual(list(concat.input), [f"past_{kind}", name])
                self.assertEqual(consumer.input[0], name + "_full")
                self.assertEqual(graph.output[index].type.tensor_type.shape.dim[2].dim_value, rows)

    def test_reject_cache_append_along_another_axis(self):
        with self.assertRaisesRegex(ValueError, "KV append"):
            expose_new_rows(graph_with_append(axis=1), ROWS)


if __name__ == "__main__":
    unittest.main()
