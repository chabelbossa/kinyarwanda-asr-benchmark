import unittest

from rwbench.compare import match_clips, p90


class CompareTests(unittest.TestCase):
    def test_pairs_successful_rows_by_id_despite_order_and_missing_records(self):
        one = {
            "a": {"status": "ok", "latency_s": 1.0},
            "b": {"status": "ok", "latency_s": 3.0},
            "c": {"status": "failed", "latency_s": None},
            "d": {"status": "ok", "latency_s": 9.0},
        }
        four = {
            "b": {"status": "ok", "latency_s": 2.0},
            "c": {"status": "ok", "latency_s": 5.0},
            "a": {"status": "ok", "latency_s": 0.5},
            "e": {"status": "ok", "latency_s": 4.0},
        }
        self.assertEqual(match_clips(one, four), [(one["a"], four["a"]), (one["b"], four["b"])])

    def test_p90_interpolates_and_handles_small_samples(self):
        self.assertIsNone(p90([]))
        self.assertEqual(p90([3.0]), 3.0)
        self.assertAlmostEqual(p90([5.0, 1.0, 2.0]), 4.4)

    def test_success_without_latency_is_rejected(self):
        bad = {"a": {"status": "ok", "latency_s": None}}
        good = {"a": {"status": "ok", "latency_s": 0.5}}
        with self.assertRaisesRegex(ValueError, "a: invalid measured latency"):
            match_clips(bad, good)
