import unittest

from rwbench.metrics import error_counts, normalize, summarize
from rwbench.worker import row_for


class MetricsTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize("  N’ÚMUCO—IYA\u0301CU! 23 "), "númuco iyácu 23")
        self.assertEqual(normalize("N'UMUCO, n‘umuco; nʼumuco."), "numuco numuco numuco")
        self.assertEqual(normalize("  … "), "")

    def test_edit_counts(self):
        counts = error_counts("a b c", "a d c e")
        self.assertEqual(counts, {
            "word_edits": 2, "reference_words": 3, "char_edits": 2, "reference_chars": 3,
        })
        self.assertEqual(error_counts("ijambo kabiri", "")["word_edits"], 2)
        self.assertEqual(error_counts("ni byiza", "nibyiza")["char_edits"], 0)

    def test_corpus_uses_edit_totals_and_successful_duration(self):
        base = {"id": "a", "pcm_sha256": "0" * 64, "samples": 16_000, "reference": "a"}
        rows = [
            {"status": "ok", "duration_s": 1, "decode_s": .5, "latency_s": .8,
             "errors": error_counts("a", "")},
            {"status": "ok", "duration_s": 4, "decode_s": 1, "latency_s": 1.2,
             "errors": error_counts("a b c d", "a b c d")},
            row_for(base, "failed", error="example failure"),
            row_for(base, "not_run", error="warm-up failed"),
        ]
        scores = summarize(rows)
        self.assertEqual((scores["attempted"], scores["succeeded"], scores["failed"], scores["not_run"]),
                         (3, 2, 1, 1))
        self.assertEqual(scores["wer"], .2)
        self.assertEqual(scores["cer"], .2)
        self.assertEqual(scores["decode_rtf"], .3)
        self.assertEqual(scores["clip_rtf"], .4)
        self.assertEqual(scores["median_clip_latency_s"], 1.0)
        self.assertIsNone(summarize(rows[2:])["wer"])
        self.assertIsNone(summarize(rows[2:])["clip_rtf"])
