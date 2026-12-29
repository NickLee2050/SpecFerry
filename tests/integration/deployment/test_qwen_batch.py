"""Offline comparison manifests for sealed Qwen generation snapshots."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.validate.qwen3_5.batch_pairs import snapshot_batch
from tools.validate.qwen3_5.generation import TOLERANCES


class QwenBatchTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.fixture, self.device = root / "request", root / "native"
        self.fixture.mkdir()
        self.device.mkdir()
        self.request = {"capacity": 7, "repeats": 2}
        self.kv = np.arange(42, dtype="<f2").reshape(1, 2, 7, 3)
        self.specs = {}
        for name, array in {
            "hidden": np.ones((1, 1, 4), dtype="<f2"),
            "recurrent": np.ones((1, 2, 2, 2), dtype="<f4"),
            "keys": self.kv,
            "values": -self.kv,
        }.items():
            expected = array[:, :, :3] if name in ("keys", "values") else array
            self.specs[name] = {"shape": list(expected.shape), "dtype": array.dtype.str}
            expected.tofile(self.fixture / f"expected.{name}.bin")
            for index in range(2):
                array.tofile(self.device / f"measured.{index}.{name}.bin")
        self.write_contract()

    def write_contract(self):
        (self.fixture / "request.json").write_text(json.dumps(self.request))
        reference = {"consumed": 3, "snapshots": self.specs}
        (self.fixture / "reference.json").write_text(json.dumps(reference))

    def test_read_only_per_head_visibility_and_state_tolerance(self):
        with snapshot_batch(self.fixture, self.device) as manifest:
            pairs = [json.loads(line) for line in manifest.read_text().splitlines()]
            self.assertEqual(len(pairs), 8)
            self.assertEqual(
                {row["id"] for row in pairs},
                {f"request.{i}.{name}" for name in self.specs for i in range(2)},
            )
            for pair in pairs:
                state = pair["id"].endswith(".recurrent")
                tolerance = TOLERANCES[
                    "fp32_state_from_fp16_pipeline" if state else "fp16_pipeline"
                ]
                self.assertEqual(pair["dtype"], "f32" if state else "f16")
                self.assertEqual({k: pair[k] for k in tolerance}, tolerance)
                actual = Path(pair["actual"]).read_bytes()
                self.assertEqual(actual, Path(pair["reference"]).read_bytes())
                self.assertEqual(len(actual), pair["elements"] * (4 if state else 2))
        self.assertFalse(manifest.parent.exists())
        self.assertEqual((self.device / "measured.1.keys.bin").read_bytes(), self.kv.tobytes())

    def test_missing_and_truncated_files_do_not_publish_a_partial_batch(self):
        for path in (self.fixture / "expected.hidden.bin", self.device / "measured.1.values.bin"):
            data = path.read_bytes()
            for damaged in (None, data[:-1], data + b"\0"):
                if damaged is None:
                    path.unlink()
                else:
                    path.write_bytes(damaged)
                with self.assertRaisesRegex(ValueError, "missing or wrong-size"):
                    with snapshot_batch(self.fixture, self.device):
                        self.fail("published a malformed snapshot")
            path.write_bytes(data)

    def test_reject_invalid_declarations_before_comparison(self):
        for obj, key, value in (
            (self.specs["recurrent"], "dtype", "<i4"),
            (self.specs["hidden"], "shape", [1, True, 4]),
            (self.specs["keys"], "shape", [1, 2, 1, 9]),
            (self.request, "capacity", 2),
            (self.request, "repeats", 0),
        ):
            previous = obj[key]
            obj[key] = value
            self.write_contract()
            with self.subTest(key=key), self.assertRaises(ValueError):
                with snapshot_batch(self.fixture, self.device):
                    self.fail("published malformed metadata")
            obj[key] = previous
