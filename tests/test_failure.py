import tempfile
import unittest
import wave
from pathlib import Path

from rwbench.io import sha256
from rwbench.worker import transcribe


class FailureTests(unittest.TestCase):
    def test_missing_audio_is_failure_with_null_measurements(self):
        clip = {"id": "missing", "pcm_sha256": "0" * 64, "samples": 16_000, "reference": "Muraho"}
        with tempfile.TemporaryDirectory() as tmp:
            row = transcribe(clip, Path(tmp), lambda _: self.fail("must not call inference"))
        self.assertEqual(row["id"], "missing")
        self.assertEqual(row["status"], "failed")
        self.assertIn("FileNotFoundError", row["error"])
        for key in ("latency_s", "decode_s", "hypothesis", "errors"):
            self.assertIsNone(row[key])

    def test_pcm_mismatch_never_runs_inference(self):
        clip = {"id": "wrong", "pcm_sha256": "0" * 64, "samples": 1, "reference": "Muraho"}
        with tempfile.TemporaryDirectory() as tmp:
            with wave.open(str(Path(tmp) / "wrong.wav"), "wb") as wav:
                wav.setparams((1, 2, 16_000, 1, "NONE", "not compressed"))
                wav.writeframes(b"\0\0")
            row = transcribe(clip, Path(tmp), lambda _: self.fail("must not call inference"))
        self.assertEqual(row["status"], "failed")
        self.assertIn("PCM differs", row["error"])

    def test_empty_hypothesis_still_scores_deletions(self):
        pcm = b"\0\0"
        clip = {"id": "empty", "pcm_sha256": sha256(pcm), "samples": 1, "reference": "Muraho"}
        with tempfile.TemporaryDirectory() as tmp:
            with wave.open(str(Path(tmp) / "empty.wav"), "wb") as wav:
                wav.setparams((1, 2, 16_000, 1, "NONE", "not compressed"))
                wav.writeframes(pcm)
            row = transcribe(clip, Path(tmp), lambda _: ("", 0.0, 1, True))
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["errors"]["word_edits"], 1)

    def test_setup_failure_writes_not_run_rows_and_summary(self):
        import json
        from unittest.mock import patch

        from rwbench.worker import sweep

        clips = [
            {"id": clip_id, "pcm_sha256": "0" * 64, "samples": 1, "reference": "Muraho"}
            for clip_id in ["one", "two"]
        ]
        with tempfile.TemporaryDirectory() as tmp, patch(
            "rwbench.worker.confirm_network_denied", side_effect=RuntimeError("probe failed")
        ):
            root = Path(tmp)
            result = sweep({"evaluation": clips}, "digest", root, root, 1, None)
            rows = [json.loads(line) for line in (root / "clips.jsonl").read_text().splitlines()]
            summary = json.loads((root / "summary.json").read_text())
        self.assertEqual(result, 1)
        self.assertEqual([(r["id"], r["status"]) for r in rows], [("one", "not_run"), ("two", "not_run")])
        self.assertEqual(summary["failure"], "RuntimeError: probe failed")
        self.assertEqual(summary["not_run"], 2)
        self.assertIsNone(summary["load_s"])
        self.assertIsNone(summary["wer"])
