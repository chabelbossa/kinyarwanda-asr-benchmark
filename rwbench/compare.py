import json
import math
from collections import defaultdict
from statistics import median, quantiles

from .io import SAMPLE_RATE, read_manifest
from .metrics import summarize
from .report import COMPARABLE_FIELDS, MIB, number


def read_sweep(directory, threads, digest, clip_hashes):
    summary = json.loads((directory / "summary.json").read_text())
    if (
        summary["manifest_sha256"] != digest
        or summary["threads_requested"] != threads
        or summary["threads_reported"] != threads
    ):
        raise ValueError(f"{directory}: manifest or thread verification failed")

    rows = {}
    for line in (directory / "clips.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        clip_id = row["id"]
        if clip_id in rows or clip_id not in clip_hashes or row["pcm_sha256"] != clip_hashes[clip_id]:
            raise ValueError(f"{directory}: invalid or duplicate clip record {clip_id}")
        rows[clip_id] = row
    return rows, summary


def match_clips(one, four):
    matched = []
    for clip_id in sorted(one.keys() & four.keys()):
        left, right = one[clip_id], four[clip_id]
        if left["status"] != "ok" or right["status"] != "ok":
            continue
        for row in (left, right):
            latency = row["latency_s"]
            if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
                raise ValueError(f"{clip_id}: invalid measured latency")
        matched.append((left, right))
    return matched


def p90(values):
    if len(values) < 2:
        return values[0] if values else None
    return quantiles(values, n=10, method="inclusive")[8]


def comparison_stats(matched, expected_count, deltas, peaks):
    by_threads = {}
    for index, threads in enumerate((1, 4)):
        rows = [pair[index] for pair in matched]
        scores = summarize(rows)
        by_threads[str(threads)] = {
            "p90_latency_s": p90([row["latency_s"] for row in rows]),
            "peak_rss_bytes": peaks[threads],
            "wer": scores["wer"],
            "cer": scores["cer"],
            "clip_rtf": scores["clip_rtf"],
        }
    return {
        "matched": len(matched),
        "expected": expected_count,
        "median_latency_change_s": median(deltas) if deltas else None,
        "by_threads": by_threads,
        "four_faster": sum(four["latency_s"] < one["latency_s"] for one, four in matched),
        "raw_transcript_changes": sum(one["hypothesis"] != four["hypothesis"] for one, four in matched),
        "normalized_transcript_changes": sum(
            one["normalized_hypothesis"] != four["normalized_hypothesis"] for one, four in matched
        ),
    }


def comparison_row(label, stats):
    one, four = (stats["by_threads"][str(threads)] for threads in (1, 4))
    matched, expected = stats["matched"], stats["expected"]
    return (
        f"| {label} | {matched}/{expected} | {number(stats['median_latency_change_s'])} | "
        f"{number(one['p90_latency_s'])} / {number(four['p90_latency_s'])} | "
        f"{number(one['peak_rss_bytes'], scale=1/MIB, digits=1)} / "
        f"{number(four['peak_rss_bytes'], scale=1/MIB, digits=1)} | "
        f"{stats['four_faster']}/{matched} | "
        f"{stats['raw_transcript_changes']} / {stats['normalized_transcript_changes']} |"
    )


def comparison_data(run_dirs):
    """Export verified timings and agreement counts without audio or text."""
    rounds = []
    common = None
    inputs = {}
    all_matches = []
    deltas_by_id = defaultdict(list)
    max_peaks = {1: 0, 4: 0}
    expected_total = 0
    for run_dir in run_dirs:
        run = json.loads((run_dir / "run.json").read_text())
        manifest, digest = read_manifest(run_dir / "manifest.json")
        schedule = run["schedule"]
        if run["mode"] != "benchmark" or run["manifest_sha256"] != digest:
            raise ValueError(f"{run_dir}: expected a benchmark run and its original manifest")
        if not schedule or len(schedule) % 2:
            raise ValueError(f"{run_dir}: expected an even number of scheduled sweeps")
        clip_hashes = {clip["id"]: clip["pcm_sha256"] for clip in manifest["evaluation"]}

        for index in range(0, len(schedule), 2):
            round_threads = schedule[index:index + 2]
            if sorted(round_threads) != [1, 4]:
                raise ValueError(f"{run_dir}: expected one 1-thread and one 4-thread sweep per round")
            sweeps, peaks = {}, {}
            for offset, threads in enumerate(round_threads, index + 1):
                directory = run_dir / f"sweep-{offset:02d}-t{threads}"
                sweeps[threads], summary = read_sweep(directory, threads, digest, clip_hashes)
                signature = (digest, run["machine"], *(summary[key] for key in COMPARABLE_FIELDS))
                if common is not None and signature != common:
                    raise ValueError(f"{directory}: manifest, machine or runtime differs across sweeps")
                if common is None:
                    inputs = {
                        "machine": run["machine"],
                        "checkpoint": {"repo_id": summary["model"], "revision": summary["model_revision"]},
                        "dataset": {key: manifest["source"].get(key) for key in ("repo_id", "revision", "split")},
                        "manifest_sha256": digest,
                        "audio_duration_s": sum(clip["samples"] for clip in manifest["evaluation"]) / SAMPLE_RATE,
                    }
                    common = signature
                peaks[threads] = summary["peak_rss_bytes"]
                max_peaks[threads] = max(max_peaks[threads], peaks[threads])

            matched = match_clips(sweeps[1], sweeps[4])
            deltas = []
            for one, four in matched:
                delta = four["latency_s"] - one["latency_s"]
                deltas.append(delta)
                deltas_by_id[one["id"]].append(delta)
            all_matches.extend(matched)
            expected_total += len(clip_hashes)
            rounds.append({
                "run": run_dir.name,
                "round": index // 2 + 1,
                "order": round_threads,
                **comparison_stats(matched, len(clip_hashes), deltas, peaks),
            })

    # Every clip gets one vote in the overall median, even with unequal repeats.
    return {
        "inputs": inputs,
        "distinct_clips": len(deltas_by_id),
        "rounds": rounds,
        "overall": comparison_stats(
            all_matches, expected_total, [median(deltas) for deltas in deltas_by_id.values()], max_peaks,
        ),
    }


def paired_comparison(data):
    lines = [
        "## Paired latency by clip ID",
        "",
        "| Run and round | Matched observations | Median latency change, 4 − 1 (s) | "
        "p90, 1 / 4 (s) | Peak RSS, 1 / 4 (MiB) | Faster at 4 threads | "
        "Transcript changes, raw / normalized |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for round_ in data["rounds"]:
        lines.append(comparison_row(f"`{round_['run']}` round {round_['round']}", round_))
    lines.append(comparison_row("**Overall**", data["overall"]))
    lines.extend([
        "",
        f"The comparison pairs **{data['distinct_clips']} distinct clip IDs** across "
        f"**{data['overall']['matched']} matched observations**. Each round pairs successful records by clip ID "
        "from its two scheduled sweeps. The overall latency change takes the median change across rounds "
        "for each clip and then the median across clips. The overall p90 pools matched latencies for each "
        "setting and uses linear interpolation. Overall RSS is the maximum measured worker peak for each "
        "setting. A negative latency change favors four threads.",
    ])
    return "\n".join(lines)
