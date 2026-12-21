"""Compare the isolated RK1828 Prefill solves with a serial FP64 recurrence."""

import unittest

import numpy as np
from onnx.reference import ReferenceEvaluator

from tools.deploy.export.rk1828.common.deltanet import DeltaGeometry
from tools.deploy.export.rk1828.qwen4.delta import (
    CHANNELS,
    PROJECTION,
    VALUE_WIDTH,
    WEIGHTS,
    build_projected_chunk,
)
from tools.deploy.export.rk1828.qwen_delta_chunk import QWEN4, QWEN35, build_chunk


def serial(state, beta, decay, key, query, value):
    """Apply one token in place with contiguous groups of value heads per key."""
    group = len(value) // len(key)
    key = np.repeat(key, group, axis=0)
    query = np.repeat(query, group, axis=0)
    state *= decay[:, :, None]
    prediction = np.einsum("hi,hij->hj", key, state)
    correction = beta * (value - prediction)
    state += key[:, :, None] * correction[:, None, :]
    return np.einsum("hi,hij->hj", query, state)


class ChunkTest(unittest.TestCase):
    def assert_matches(self, actual, reference):
        error = np.linalg.norm(actual.reshape(reference.shape) - reference)
        self.assertLess(error / np.linalg.norm(reference), 1e-5)

    def test_rows_and_carried_state(self):
        rng = np.random.default_rng(42)
        for shape, width in ((QWEN35, 32), (QWEN35, 64), (QWEN4, 8), (QWEN4, 64)):
            with self.subTest(width=width, shape=shape):
                graph = build_chunk(width, shape)
                model = ReferenceEvaluator(graph)
                initial = rng.normal(0, 0.05, shape.state_shape).astype(np.float32)
                state = initial.reshape(shape.value_heads, shape.key_dim, shape.value_dim).astype(
                    np.float64
                )
                for _ in range(2):
                    gate_shape = (width, shape.value_heads, 1)
                    beta = rng.random(gate_shape, dtype=np.float32)
                    decay = rng.uniform(0.95, 1.0, gate_shape).astype(np.float32)
                    decay[:, 0] = 1
                    decay[width // 2, 1] = 0
                    qk_shape = (width, shape.key_heads, shape.key_dim)
                    key = rng.standard_normal(qk_shape, dtype=np.float32)
                    key /= np.linalg.norm(key, axis=-1, keepdims=True)
                    query = rng.standard_normal(qk_shape, dtype=np.float32) / shape.key_dim
                    value = rng.standard_normal(
                        (width, shape.value_heads, shape.value_dim), dtype=np.float32
                    )
                    key_name = "L0_key_norm_rounded_fp32" if shape == QWEN35 else "L0_key_norm_fp32"
                    rows, initial = model.run(
                        None,
                        {
                            "L0_beta_heads": beta.reshape(-1, 1, 1),
                            "L0_decay_heads": decay.reshape(-1, 1, 1),
                            key_name: key.reshape(-1, 1, shape.key_dim),
                            "L0_scaled_query_fp32": query.reshape(-1, 1, shape.key_dim),
                            "L0_value_fp32": value.reshape(-1, 1, shape.value_dim),
                            "L0_past_recurrent": initial,
                        },
                    )
                    expected = np.stack(
                        [
                            serial(state, beta[i], decay[i], key[i], query[i], value[i])
                            for i in range(width)
                        ]
                    )
                    self.assert_matches(rows, expected)
                    self.assert_matches(initial, state)

    def test_projected_qwen4_rows(self):
        # Independent M1 reference includes all four taps, head scaling, learned
        # gate offsets and final RMS normalization from the host implementation.
        rng = np.random.default_rng(67)
        weights = rng.normal(0, 0.25, WEIGHTS).astype(np.float32)
        model = ReferenceEvaluator(build_projected_chunk(8, weights))
        kernel, bias, log_a, norm = np.split(weights.astype(np.float64), [32768, 32800, 32832])
        kernel = kernel.reshape(8192, 4)
        recurrent = rng.normal(0, 0.01, QWEN4.state_shape).astype(np.float32)
        history = rng.normal(0, 0.25, (CHANNELS, 4)).astype(np.float32)
        state = recurrent.reshape(32, 128, 128).astype(np.float64)
        taps = history.astype(np.float64)

        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        def normalize(rows):
            return rows / np.sqrt(np.sum(rows**2, axis=1, keepdims=True) + 1e-6)

        for _ in range(2):
            projection = rng.standard_normal((8, PROJECTION), dtype=np.float32)
            delta, history, recurrent = model.run(
                None,
                {
                    "projection": projection,
                    "past_convolution": history,
                    "past_recurrent": recurrent,
                },
            )
            expected = []
            for row in projection.astype(np.float64):
                channels, gate, a, b = np.split(row, [8192, 12288, 12320])
                taps = np.column_stack([taps[:, 1:], channels])
                filtered = np.sum(kernel * taps, axis=1)
                query, key, value = np.split(filtered * sigmoid(filtered), [2048, 4096])
                decay = np.exp(-np.exp(log_a) * np.logaddexp(0, a + bias))
                result = serial(
                    state,
                    sigmoid(b)[:, None],
                    decay[:, None],
                    normalize(key.reshape(16, 128)),
                    normalize(query.reshape(16, 128)) / np.sqrt(128),
                    value.reshape(32, 128),
                )
                result /= np.sqrt(np.mean(result**2, axis=1, keepdims=True) + 1e-6)
                expected.append((result * norm).reshape(VALUE_WIDTH) * sigmoid(gate))
            np.testing.assert_array_equal(history, taps)
            self.assert_matches(recurrent, state)
            self.assert_matches(delta, np.stack(expected))

    def test_reject_invalid_layouts_and_weights(self):
        with self.assertRaises(ValueError):
            DeltaGeometry(3, 8, 128, 128)
        with self.assertRaises(ValueError):
            build_chunk(17)
        with self.assertRaises(ValueError):
            build_projected_chunk(8, np.ones(WEIGHTS - 1, dtype=np.float32))
        with self.assertRaises(ValueError):
            build_projected_chunk(8, np.full(WEIGHTS, np.inf, dtype=np.float32))
