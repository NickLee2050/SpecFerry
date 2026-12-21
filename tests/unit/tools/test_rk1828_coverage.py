import json
import tempfile
import unittest
from pathlib import Path

from tools.benchmark import rk1828_coverage as coverage


class QueueCoverageTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.sample = dict(
            model="Gemma4-12B",
            backend="Session",
            precision="W4A16",
            capacity="66",
            input="64",
            prompt_ids=" ".join(map(str, range(64))),
            limit="2",
            output="2",
            stop="max_new_tokens",
            ids="1 2",
            valid=True,
            repeat="1",
            tag="test",
            ttft_s="1",
            wall_s="1.5",
            output_tok_s="1.333333",
            decode_tok_s="2",
        )
        (self.root / "g4-64.ids").write_text(self.sample["prompt_ids"])

    def test_workload_distinguishes_variable_caps_and_fixed_requests(self):
        for length, cap in ((896, 16), (896, 128), (193, 64), (384, 16)):
            self.assertTrue(coverage.BASELINE.admits(length, cap))
        for length, cap in ((896, 6), (193, 16), (384, 64), (385, 16)):
            self.assertFalse(coverage.BASELINE.admits(length, cap))

    def test_checks_input_capacity_and_post_first_rate(self):
        coverage.validate(self.sample, [self.root])
        for change in (
            dict(prompt_ids="0 " * 64),
            dict(capacity=65),
            dict(output=1),
            dict(decode_tok_s=1.333),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                coverage.validate(self.sample | change, [self.root])

    def test_live_queue_requires_terminal_record_and_release(self):
        evidence = self.root / "evidence"
        evidence.mkdir()
        run = self.root / "results/test"
        run.mkdir(parents=True)
        (evidence / "samples.jsonl").write_text(json.dumps(self.sample) + "\n" + '{"tag":')
        tasks = evidence / "tasks.tsv"
        tasks.write_text("time\ttest\trunning\t30\n")
        self.assertEqual(list(coverage.released_samples(self.root)), [])
        tasks.write_text("time\ttest\tobserved\t1\n")
        (run / "pass").touch()
        (run / "status").write_text("0")
        (run / "command").write_text("session")
        with self.assertRaises(ValueError):
            list(coverage.released_samples(self.root))
        (run / "released").touch()
        self.assertEqual(list(coverage.released_samples(self.root)), [(["session"], [self.sample])])
        (run / "halt").touch()
        with self.assertRaises(ValueError):
            list(coverage.released_samples(self.root))

    def test_capacity_estimates_stay_open_until_explicitly_excluded(self):
        ledger = {
            1: dict(backend="SpecFerry", scope="excluded-capacity", runs=0),
            2: dict(backend="SpecFerry", scope="capacity", runs=0),
            3: dict(backend="SpecFerry", scope="diagnostic", runs=1),
        }
        self.assertEqual(
            coverage.coverage_summary(ledger, "SpecFerry"),
            "SpecFerry 1/2 executed including 1 diagnostic, 1 excluded for capacity",
        )

    def test_rows_from_one_run_do_not_count_as_repeats(self):
        with self.assertRaises(ValueError):
            coverage.summarize([self.sample] * 3, "native", "run")
        repeats = [self.sample | dict(repeat=str(i)) for i in range(1, 4)]
        self.assertEqual(coverage.summarize(repeats, "native", "run")["scope"], "repeated")
        repeats[2]["ids"] = "9 8"
        with self.assertRaises(ValueError):
            coverage.summarize(repeats, "native", "run")

    def test_preserve_diagnostics_and_do_not_promote_a_short_control(self):
        sample = self.sample | dict(backend="SpecFerry", model="Gemma4-14B-A4B")
        row = coverage.summarize([sample], "M1", "batch")
        self.assertEqual(row["scope"], "diagnostic")
        paired = dict(row, path="paired", scope="repeated", runs=3, cap=16)
        joined = dict(paired, path="paired-compact-joined")
        self.assertGreater(coverage.priority(joined), coverage.priority(paired))
        self.assertLess(coverage.priority(dict(joined, cap=6)), coverage.priority(paired))

    def test_matched_screen_directions_and_single_token(self):
        left = dict(self.sample, backend="SpecFerry", precision="W6A16")
        right = dict(self.sample, ttft_s="0.25", wall_s="0.5", output_tok_s=4, decode_tok_s=4)
        pair = {
            name: dict(source="G/test", cards=2, policy="greedy", samples=[row])
            for name, row in (("spec", left), ("session", right))
        }
        result = coverage.matched_screen(pair, [self.root])
        self.assertEqual(result["ttft_s_gap"], "4.0000")
        self.assertEqual(result["decode_tok_s_gap"], "2.0000")
        self.assertEqual(result["wall_s_gap"], "3.0000")
        for row in (left, right):
            row.update(output="1", ids="1", stop="eos", output_tok_s=1 / float(row["wall_s"]))
        self.assertEqual(coverage.matched_screen(pair, [self.root])["decode_tok_s_gap"], "")
        pair["session"]["policy"] = "sample"
        with self.assertRaises(ValueError):
            coverage.matched_screen(pair, [self.root])

    def test_mixed_precision_and_duplicate_repeat_labels(self):
        for change in (dict(repeat="2", precision="W6A16"), dict(repeat=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                coverage.summarize([self.sample, self.sample | change], "native", "test")

    def test_deferred_without_samples_and_released_merge_idempotence(self):
        evidence = self.root / "evidence"
        evidence.mkdir()
        tasks = evidence / "tasks.tsv"
        tasks.write_text("time\tlater\tdecode-deferred\t80\n")
        issues = []
        self.assertEqual(list(coverage.released_samples(self.root, issues, "E")), [])
        self.assertEqual(issues, [("E/later", "decode-deferred (80)")])
        run = self.root / "results/test"
        run.mkdir(parents=True)
        for name, data in (
            ("command", "session"),
            ("status", "0"),
            ("pass", "ok"),
            ("released", "ok"),
        ):
            (run / name).write_text(data)
        tasks.write_text("time\ttest\tobserved\t1\n")
        sample = dict(self.sample, limit="16", capacity="128", stop="eos")
        (evidence / "samples.jsonl").write_text(json.dumps(sample) + "\n")
        row = coverage.summarize([sample], "native", "E")
        ledger = {coverage.key(row): dict(row, runs=0, scope="pending", cap="")}
        for _ in range(2):
            coverage.update(ledger, "E", self.root, [self.root])
        self.assertEqual(list(ledger.values()), [row])

    def test_screen_repetition_requires_unique_request_and_repeat(self):
        rows = [dict(self.sample, index=i) for i in (1, 2, 3)]
        self.assertEqual(coverage.summarize(rows, "screen", "K")["runs"], 3)
        with self.assertRaises(ValueError):
            coverage.summarize(rows + [rows[0]], "screen", "K")
        with self.assertRaises(ValueError):
            coverage.summarize(rows, "native", "K")
