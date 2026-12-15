"""Compare the isolated RK1828 Prefill solve with a serial FP64 recurrence."""

import unittest

import numpy as np
from onnx.reference import ReferenceEvaluator

from tools.deploy.export.rk1828.qwen_delta_chunk import DIM, HEADS, build_chunk


class ChunkTest(unittest.TestCase):
    def test_rows_and_carried_state(self):
        rng = np.random.default_rng(42)
        for width in (32, 64):
            with self.subTest(width=width):
                model = ReferenceEvaluator(build_chunk(width))
                initial = rng.normal(0, 0.05, (HEADS * DIM, DIM)).astype(np.float32)
                state = initial.reshape(HEADS, DIM, DIM).astype(np.float64)
                for _ in range(2):
                    shape = (width, HEADS, DIM)
                    beta = rng.random((width, HEADS, 1), dtype=np.float32)
                    decay = rng.uniform(0.95, 1.0, beta.shape).astype(np.float32)
                    decay[:, 0] = 1
                    decay[width // 2, 1] = 0
                    key = rng.standard_normal(shape, dtype=np.float32)
                    key /= np.linalg.norm(key, axis=-1, keepdims=True)
                    query = rng.standard_normal(shape, dtype=np.float32) / DIM
                    value = rng.standard_normal(shape, dtype=np.float32)
                    rows, initial = model.run(
                        None,
                        {
                            "L0_beta_heads": beta.reshape(-1, 1, 1),
                            "L0_decay_heads": decay.reshape(-1, 1, 1),
                            "L0_key_norm_rounded_fp32": key.reshape(-1, 1, DIM),
                            "L0_scaled_query_fp32": query.reshape(-1, 1, DIM),
                            "L0_value_fp32": value.reshape(-1, 1, DIM),
                            "L0_past_recurrent": initial,
                        },
                    )

                    expected = np.empty(shape, dtype=np.float64)
                    for i in range(width):
                        state *= decay[i, :, :, None]
                        prediction = np.einsum("hi,hij->hj", key[i], state)
                        correction = beta[i] * (value[i] - prediction)
                        state += key[i, :, :, None] * correction[:, None, :]
                        expected[i] = np.einsum("hi,hij->hj", query[i], state)

                    for actual, reference in ((rows, expected), (initial, state)):
                        error = np.linalg.norm(actual.reshape(reference.shape) - reference)
                        self.assertLess(error / np.linalg.norm(reference), 1e-5)
