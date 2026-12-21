"""Offline checks for Gemma4 decoder bindings and placement budgets."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.deploy.export.rk1828.common.placement import MIB, graph_cost
from tools.deploy.export.rk1828.gemma4 import bank as gemma_bank
from tools.deploy.export.rk1828.gemma4 import package as gemma_package


class FixedKVPlacement(unittest.TestCase):
    def test_only_one_extra_kv_allowance_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tmp").mkdir()
            (root / "model.weight").write_bytes(b"w")
            ports = [
                dict(name=name, plan_size=64)
                for name in ("hidden", "cos", "sin", "key", "value", "mask")
            ]
            for port in ports[3:5]:
                port.update(
                    type="float16",
                    layout="NC1HWC2",
                    orig_shape=[1, 2, 1023, 512],
                    shape=[1, 1, 1023, 512, 16],
                    plan_core_id=0,
                    plan_size=16760832,
                    stride=[8380416, 8380416, 8192, 16, 1],
                )
            core = dict(core_index=0, weights_size=1, total_size=552 * MIB)
            report = dict(
                header=dict(io_configs=[dict(inputs=ports, outputs=[dict(plan_size=64)])]),
                sub_models=[dict(compute_graphs=[dict(memory_allocations=[core])])],
            )
            (root / "tmp/model_report.html").write_text("const modelData = " + json.dumps(report))
            shape = gemma_package.moe_history_shape(5, 1024)
            single = graph_cost(root, fixed_kv_shape=shape)
            self.assertEqual(single, 552 * MIB + 2 * 16760832 + 10 * 4096 + 262144)
            self.assertEqual(graph_cost(root) - single, 2 * 16760832)
            with self.assertRaisesRegex(ValueError, "static KV"):
                graph_cost(root, fixed_kv_shape=gemma_package.moe_history_shape(0, 1024))

    def test_reduced_margin_is_limited_to_two_cores(self):
        costs = [{(card, i): 590 * MIB for i in range(2)} for card in range(4)]
        gemma_package.place_fixed_kv(costs)
        costs[0][0, 2] = 560 * MIB
        with self.assertRaisesRegex(ValueError, "ordinary core"):
            gemma_package.place_fixed_kv(costs)
        with self.assertRaisesRegex(ValueError, "Fixed KV"):
            gemma_package.pack(None, None, variant="e4b", fixed_kv_budget=True)


def bank(root, layout, names):
    costs = {name: MIB for name in names}
    for name in costs:
        (root / name).mkdir(parents=True)
        (root / name / "model.weight").write_bytes(b"w")
    (root / "bank.txt").write_text(f"gemma4-e4b-c512-w4a16-v1 {layout}\n")
    (root / "costs.json").write_text(json.dumps(costs))
    return costs


class E4BPlacement(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.single = self.root / "m1"
        self.wide = self.root / "m128"
        layers = [f"layer-{i:02}/attention" for i in range(42)]
        heads = [f"head{i}" for i in range(4)]
        self.costs = bank(self.single, "1 packed", [*layers, "ple", *heads])
        (self.single / "placement.tsv").write_text("specferry-gemma4-e4b-c512-w4a16-v1\n")
        bank(self.wide, "128 producers", [*layers, "ple"])

    def test_integrated_m1_requires_matching_precision(self):
        (self.single / "bank.txt").unlink()
        (self.single / "plan.json").write_text(json.dumps({"bytes_by_graph": [self.costs]}))
        header = "gemma4-e4b-c512-w6a16-v1"
        (self.single / "placement.tsv").write_text(f"specferry-{header} packed-m1\n")
        with self.assertRaisesRegex(ValueError, "C512 base"):
            gemma_bank.paired_plan(self.single, self.wide)
        (self.wide / "bank.txt").write_text(f"{header} 128 producers\n")
        plan = gemma_bank.paired_plan(self.single, self.wide)
        self.assertEqual(len(plan["placements"]), 90)

    def test_fixed_placement_counts_both_banks(self):
        plan = gemma_bank.paired_plan(self.single, self.wide)
        placements = plan["placements"]
        self.assertEqual(len(placements), 90)
        self.assertEqual(plan["weight_bytes"], 90)
        self.assertEqual(placements["layer-10/attention"], (0, 2))
        self.assertEqual(placements["wide/layer-11/attention"], (1, 7))
        self.assertEqual(placements["wide/layer-41/attention"], (3, 5))
        self.assertEqual(placements["head3"], (3, 2))
        self.assertEqual(plan["bytes_by_core"][0], [n * MIB for n in (3, 3, 4, 3, 3, 3, 4, 2)])

    def test_c1024_moves_only_two_wide_layers_for_w8(self):
        (self.single / "bank.txt").unlink()
        (self.single / "plan.json").write_text(json.dumps({"bytes_by_graph": [self.costs]}))
        for bits, target in ((4, 0), (6, 0), (8, 4)):
            profile = f"gemma4-e4b-c1024-w{bits}a16-v1"
            (self.single / "placement.tsv").write_text(f"specferry-{profile} packed-m1\n")
            (self.wide / "bank.txt").write_text(f"{profile} 128 producers\n")
            placements = gemma_bank.paired_plan(self.single, self.wide)["placements"]
            for i in range(42):
                name = f"layer-{i:02}/attention"
                card = i * 4 // 42
                wide = {21: target, 32: target, 33: 3}.get(i, i % 4 + 4)
                self.assertEqual(placements[name], (card, i % 4))
                self.assertEqual(placements["wide/" + name], (card, wide))

        costs = json.loads((self.wide / "costs.json").read_text())
        costs["layer-21/attention"] = 525 * MIB
        (self.wide / "costs.json").write_text(json.dumps(costs))
        gemma_bank.paired_plan(self.single, self.wide)
        costs["layer-21/attention"] = 550 * MIB
        (self.wide / "costs.json").write_text(json.dumps(costs))
        with self.assertRaisesRegex(ValueError, "Card 2 plan exceeds budget"):
            gemma_bank.paired_plan(self.single, self.wide)

    def test_wide_projection_reuse_checks_precision_and_payload(self):
        (self.wide / "ple/model.rknn").write_bytes(b"graph")
        files = ("bank.txt", "costs.json", "ple/model.rknn", "ple/model.weight")
        (self.wide / "SHA256SUMS").write_text(
            "".join(f"{gemma_bank.digest(self.wide / name)}  {name}\n" for name in files)
        )
        target = self.root / "new"
        with self.assertRaisesRegex(ValueError, "projection reuse"):
            gemma_bank.reuse_wide_ple(self.wide, target, "w8a16")
        self.assertEqual(gemma_bank.reuse_wide_ple(self.wide, target, "w4a16"), MIB)
        self.assertTrue((target / "ple/model.weight").samefile(self.wide / "ple/model.weight"))
        (self.wide / "ple/model.rknn").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Unverified"):
            gemma_bank.reuse_wide_ple(self.wide, self.root / "invalid", "w4a16")

    def test_archived_reader_overlay_and_separate_base(self):
        base = self.root / "base"
        base.mkdir()
        base_costs = {}
        for name in ("ple", "head0", "head1", "head2", "head3"):
            (self.single / name).rename(base / name)
            base_costs[name] = self.costs.pop(name)
        (self.single / "placement.tsv").rename(base / "placement.tsv")
        (self.single / "costs.json").write_text(json.dumps(self.costs))
        (self.wide / "bank.txt").write_text("gemma4-e4b-c512-w4a16-v1 128 packed\n")
        readers = self.root / "readers"
        readers.mkdir()
        (readers / "bank.txt").write_text("gemma4-e4b-c512-w4a16-v1 128 separate\n")
        for i in range(24, 42):
            (readers / f"layer-{i}").symlink_to(self.wide / f"layer-{i}")
        plan = gemma_bank.paired_plan(
            self.single, self.wide, base=base, base_costs=base_costs, readers=readers
        )
        self.assertEqual(plan["weight_bytes"], 90)
        with self.assertRaisesRegex(ValueError, "128 producers"):
            gemma_bank.paired_plan(self.single, self.wide, base=base, base_costs=base_costs)

    def test_rejects_core_overflow(self):
        self.costs["ple"] = 510 * MIB
        (self.single / "costs.json").write_text(json.dumps(self.costs))
        with self.assertRaisesRegex(ValueError, "Card 0 plan exceeds budget"):
            gemma_bank.paired_plan(self.single, self.wide)

    def test_rejects_card_overflow_with_individually_valid_cores(self):
        # Card 0 has 23 graphs plus two projections. Each core uses at most 436 MiB.
        for root in (self.single, self.wide):
            path = root / "costs.json"
            costs = dict.fromkeys(json.loads(path.read_text()), 145 * MIB)
            costs["ple"] = MIB
            path.write_text(json.dumps(costs))
        with self.assertRaisesRegex(ValueError, "Card 0 plan exceeds budget"):
            gemma_bank.paired_plan(self.single, self.wide)

    def test_rejects_oversize_weight_before_budgeting(self):
        self.costs["layer-00/attention"] = 1025 * MIB
        (self.single / "costs.json").write_text(json.dumps(self.costs))
        with (
            patch.object(Path, "stat", return_value=SimpleNamespace(st_size=1025 * MIB)),
            self.assertRaisesRegex(ValueError, "weight size"),
        ):
            gemma_bank.paired_plan(self.single, self.wide)
