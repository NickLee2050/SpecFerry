"""Compare the isolated RK1828 Prefill solves with a serial FP64 recurrence."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx.reference import ReferenceEvaluator

ROOT = Path(__file__).resolve().parents[2]
CHANNELS = 8192
PROJECTION = 12352
VALUE_WIDTH = 4096
WEIGHTS = 32960


def execute(task, **request):
    result = subprocess.run(
        [ROOT / "build/specferry", "manage", "artifacts", "rk1828", "--json"],
        input=json.dumps({"task": task, "request": request}, default=str),
        text=True,
        capture_output=True,
        cwd=ROOT,
        timeout=90,
        env={**os.environ, "SPECFERRY_EXPORT_PYTHON": sys.executable},
    )
    if result.returncode:
        raise ValueError(result.stderr + result.stdout)
    return json.loads(result.stdout)["rows"][0]["result"]


def reference_graph(heads, width, weights=None):
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "model.onnx"
        if weights is None:
            name = "qwen3.5-0.8b" if heads == 16 else "qwen4-9b-a3b"
            execute("qwen", action="delta-chunk", width=width, model=name, output=file)
        else:
            path = Path(tmp) / "weights.f32"
            weights.tofile(path)
            execute("qwen", action="projected-delta", width=width, weights=path, output=file)
        return ReferenceEvaluator(str(file))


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
        for heads, width in ((16, 32), (32, 8)):
            with self.subTest(width=width, heads=heads):
                model = reference_graph(heads, width)
                initial = rng.normal(0, 0.05, (heads * 128, 128)).astype(np.float32)
                state = initial.reshape(heads, 128, 128).astype(np.float64)
                for _ in range(2):
                    gate_shape = (width, heads, 1)
                    beta = rng.random(gate_shape, dtype=np.float32)
                    decay = rng.uniform(0.95, 1.0, gate_shape).astype(np.float32)
                    decay[:, 0] = 1
                    decay[width // 2, 1] = 0
                    qk_shape = (width, 16, 128)
                    key = rng.standard_normal(qk_shape, dtype=np.float32)
                    key /= np.linalg.norm(key, axis=-1, keepdims=True)
                    query = rng.standard_normal(qk_shape, dtype=np.float32) / 128
                    value = rng.standard_normal((width, heads, 128), dtype=np.float32)
                    key_name = "L0_key_norm_rounded_fp32" if heads == 16 else "L0_key_norm_fp32"
                    rows, initial = model.run(
                        None,
                        {
                            "L0_beta_heads": beta.reshape(-1, 1, 1),
                            "L0_decay_heads": decay.reshape(-1, 1, 1),
                            key_name: key.reshape(-1, 1, 128),
                            "L0_scaled_query_fp32": query.reshape(-1, 1, 128),
                            "L0_value_fp32": value.reshape(-1, 1, 128),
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
        model = reference_graph(32, 8, weights)
        kernel, bias, log_a, norm = np.split(weights.astype(np.float64), [32768, 32800, 32832])
        kernel = kernel.reshape(8192, 4)
        recurrent = rng.normal(0, 0.01, (32 * 128, 128)).astype(np.float32)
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


if __name__ == "__main__":
    unittest.main()
