import statistics
import unicodedata


def normalize(text):
    """Apply the same case, apostrophe and punctuation rules to both texts."""
    text = unicodedata.normalize("NFC", text.casefold())
    cleaned = []
    for char in text:
        if char in {"'", "’", "ʼ", "‘"}:
            continue
        category = unicodedata.category(char)[0]
        cleaned.append(char if category in {"L", "M", "N"} else " ")
    return " ".join("".join(cleaned).split())


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(hypothesis, 1):
            current.append(min(current[j - 1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def error_counts(reference, hypothesis):
    ref_words, hyp_words = reference.split(), hypothesis.split()
    ref_chars, hyp_chars = reference.replace(" ", ""), hypothesis.replace(" ", "")
    return {
        "word_edits": edit_distance(ref_words, hyp_words),
        "reference_words": len(ref_words),
        "char_edits": edit_distance(ref_chars, hyp_chars),
        "reference_chars": len(ref_chars),
    }


def summarize(rows):
    successes = [row for row in rows if row["status"] == "ok"]
    counts = {
        key: sum(row["errors"][key] for row in successes)
        for key in ("word_edits", "reference_words", "char_edits", "reference_chars")
    }
    audio = sum(row["duration_s"] for row in successes)
    decode = sum(row["decode_s"] for row in successes)
    latency = sum(row["latency_s"] for row in successes)
    return {
        "attempted": len(rows) - sum(row["status"] == "not_run" for row in rows),
        "succeeded": len(successes),
        "failed": sum(row["status"] == "failed" for row in rows),
        "not_run": sum(row["status"] == "not_run" for row in rows),
        "scored_audio_s": audio,
        **counts,
        "wer": counts["word_edits"] / counts["reference_words"] if counts["reference_words"] else None,
        "cer": counts["char_edits"] / counts["reference_chars"] if counts["reference_chars"] else None,
        "decode_rtf": decode / audio if audio else None,
        "clip_rtf": latency / audio if audio else None,
        "median_decode_s": statistics.median(row["decode_s"] for row in successes) if successes else None,
        "median_clip_latency_s": statistics.median(row["latency_s"] for row in successes) if successes else None,
    }
