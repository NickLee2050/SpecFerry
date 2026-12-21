import unittest

from tools.benchmark.decode_budget import (
    Observation,
    check_capacity,
    estimate_decode,
    largest_output,
)


class DecodeBudgetTest(unittest.TestCase):
    def test_last_reserved_row(self):
        for capacity in (512, 1024, 2048):
            check_capacity(capacity - 16, 16, capacity)
            with self.assertRaises(ValueError):
                check_capacity(capacity - 15, 16, capacity)

    def test_use_raw_time_at_boundary(self):
        sample = Observation("a", "short", 18, 2, 7)
        self.assertEqual(largest_output("a", [sample]), (256, 60.0, sample))
        slower = Observation("a", "slow", 18, 2, 7.000001)
        self.assertEqual(largest_output("a", [slower])[0], 128)

    def test_ignore_equal_counts_first_token_and_other_configurations(self):
        excluded = [
            Observation("a", "equal", 16, 1, 2),
            Observation("a", "single", 1, 1, 1),
            Observation("b", "other", 12, 1, 1.01),
        ]
        self.assertIsNone(estimate_decode("a", 16, excluded))
        eos = Observation("a", "early", 12, 1, 3)
        self.assertEqual(estimate_decode("a", 16, [*excluded, eos])[1], eos)
        self.assertEqual(largest_output("a", [*excluded, eos])[0], 1024)
        with self.assertRaises(ValueError):
            estimate_decode("a", 16, [Observation("a", "bad", 2, 2, 2)])
