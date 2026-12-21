"""Check local Gemma4 Session staging without compiling or loading device graphs."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from tools.deploy.pack import rk1828_gemma_session as session


class GemmaSessionTest(unittest.TestCase):
    @patch.object(session, "CAPACITY", 3)
    @patch.object(session, "PART", 7)
    def test_rotary_blocks_and_ordered_weight_parts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, size in enumerate((14, 17)):
                model = root / f"text_seg{index}.rknn"
                model.write_bytes(b"RKNXtest")
                weights = bytes(range(size))
                model.with_suffix(".weight").write_bytes(weights)
                tables = {}
                for group, width in enumerate((256, 512)):
                    rows = np.arange(3 * width, dtype=np.float16).reshape(3, width)
                    rows += 128 * index + 64 * group
                    for kind, sign in (("sin", -1), ("cos", 1)):
                        name = f"rope_{kind}_cache_{group}"
                        blocked = (sign * rows).reshape(3, -1, 16).transpose(1, 0, 2)
                        tables[name] = np.ascontiguousarray(blocked[None, :, None, :, :])
                save_file(tables, model.with_suffix(".safetensors"), metadata={"stage": str(index)})

                dest = root / f"seg{index}"
                self.assertEqual(session.segment(model, dest), f"seg{index}\t8\t{size}")
                parts = {p.name: p.read_bytes() for p in dest.glob("weights-*")}
                expected = {f"weights-{i // 7}": weights[i : i + 7] for i in range(0, size, 7)}
                self.assertEqual(parts, expected)
                for name, table in tables.items():
                    self.assertEqual((dest / f"{name}.f16").read_bytes(), table.tobytes())

    def test_rotary_rejects_same_size_wrong_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "bad.safetensors"
            rows = np.zeros((1, session.CAPACITY, 256), dtype=np.float16)
            save_file({"rope_cos_cache_0": rows}, source)
            with self.assertRaisesRegex(ValueError, "rope_cos_cache_0"):
                session.rotary(source, root)
