"""Qwen3.5-9B C512 reuse checks independent of the vendor compiler."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.deploy.export.rk1828.common.artifacts import GRAPH_FILES, digest
from tools.deploy.export.rk1828.qwen35 import dense_package as package


def attention(index, capacity):
    return dict(
        model="qwen3_5_text",
        precision="w4a16",
        layer=index,
        cores=1,
        fixture=False,
        capacity=capacity,
        cache_owner=index,
        cache_shape=[1, 4, capacity - 1, 256],
    )


def write_graph(path):
    path.mkdir(parents=True)
    for filename in GRAPH_FILES:
        (path / filename).write_bytes(b"graph")


class DensePackage(unittest.TestCase):
    def test_c512_precision_requires_matching_layers(self):
        for precision in ("w6a16", "w8a16"):
            meta = dict(attention(3, 512), precision=precision)
            package.validate_layer(meta, 3, 512, precision)
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                package.validate_layer(meta, 3, 512)

    def test_requires_matching_attention_and_capacity(self):
        meta = attention(3, 512)
        package.validate_layer(meta, 3, 512)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            package.validate_layer(meta, 3, 128)
        meta["cache_shape"][2] = 127
        with self.assertRaisesRegex(ValueError, "KV layout"):
            package.validate_layer(meta, 3, 512)
        with self.assertRaisesRegex(ValueError, "capacity"):
            package.pack(None, None, capacity=256)

    def test_rejects_a_different_decoder_with_matching_cache_geometry(self):
        meta = attention(3, 128)
        meta["model"] = "qwen3_5_moe_text"
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            package.validate_layer(meta, 3, 128)

    def test_upgrade_reuses_only_capacity_independent_files(self):
        with tempfile.TemporaryDirectory() as temp:
            names = ("src", "c128", "src512", "c512")
            source, base, update, output = (Path(temp) / name for name in names)
            for root in (source, base, update, output):
                root.mkdir()
            for i in range(32):
                layer = f"layer-{i:02}"
                if i % 4 == 3:
                    write_graph(source / layer / "attention")
                    write_graph(update / layer / "attention")
                    (update / layer / "layer.json").write_text(json.dumps(attention(i, 512)))
                else:
                    for graph in ("projection", "output"):
                        write_graph(source / layer / graph)
                    (source / layer / "delta.f32").write_bytes(b"delta")
                (source / layer / "layer.json").write_text(json.dumps(attention(i, 128)))
            for i in range(4):
                head = source / f"head{i}"
                write_graph(head)
                info = dict(
                    start=62080 * i,
                    stop=62080 * (i + 1),
                    precision="w4a16",
                    cores=1,
                    model="qwen3_5_text",
                )
                (head / "part.json").write_text(json.dumps(info))
            for root, capacity in ((source, 128), (update, 512)):
                (root / "tables").mkdir()
                (root / "tables/full_attention.f16").write_text(str(capacity))
            (source / "tables/embed_tokens.bf16").write_bytes(b"embeddings")

            def small_link(src, dst, size):
                dst.hardlink_to(src)

            with (
                patch.object(package, "link", small_link),
                patch.object(package, "graph_cost", return_value=100) as cost,
            ):
                package.pack(source, base)
                cost.reset_mock()
                cost.return_value = 200
                package.pack(update, output, capacity=512, base=base)
                self.assertEqual(cost.call_count, 8)
            # Use complete, verified W4 manifests so rejection tests precision, not missing files.
            for precision in ("w6a16", "w8a16"):
                for previous, capacity in ((base, 512), (output, 2048)):
                    with self.subTest(precision=precision, capacity=capacity):
                        with self.assertRaisesRegex(ValueError, "matching precision"):
                            package.pack(
                                update,
                                Path(temp) / precision,
                                capacity=capacity,
                                base=previous,
                                precision=precision,
                            )
            original = (base / "placement.tsv").read_text()
            self.assertEqual(
                (output / "placement.tsv").read_text(), original.replace("c128", "c512")
            )
            self.assertTrue((output / "head0/model.weight").samefile(base / "head0/model.weight"))
            self.assertEqual((output / "tables/full_attention.f16").read_text(), "512")
            costs = json.loads((output / "plan.json").read_text())["bytes_by_graph"]
            self.assertEqual(costs[0]["layer-03/attention"], 200)
            self.assertEqual(costs[0]["layer-00/output"], 100)
            manifest = (output / "SHA256SUMS").read_text()
            for name in ("head0/model.weight", "tables/full_attention.f16"):
                self.assertIn(f"{digest(output / name)}  {name}\n", manifest)
