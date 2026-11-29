import json

from .io import SAMPLE_RATE, read_manifest
from .metrics import summarize

MIB = 1024 ** 2
COMPARABLE_FIELDS = ("model", "model_revision", "settings", "prefix_ids", "dependencies", "interop_threads_reported")


def number(value, *, scale=1, digits=3, suffix=""):
    return "—" if value is None else f"{value * scale:.{digits}f}{suffix}"


def read_worker(directory, entry, expected, digest):
    problems = []
    if entry is None:
        return [], {}, ["Worker was never started."]
    if entry["exit_code"] != 0:
        problems.append(f"Worker exit status {entry['exit_code']!r}.")
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    if not summary:
        problems.append("Missing worker summary.")
    elif (
        summary["manifest_sha256"] != digest
        or summary["threads_requested"] != entry["threads"]
        or summary["threads_reported"] != entry["threads"]
    ):
        problems.append("Manifest or thread verification failed.")

    rows = []
    rows_path = directory / "clips.jsonl"
    if rows_path.is_file():
        for index, line in enumerate(rows_path.read_text(encoding="utf-8").splitlines()):
            try:
                row = json.loads(line)
            except ValueError:
                problems.append(f"Unreadable clip row {index + 1}.")
                break
            if index >= len(expected) or (
                (row["id"], row["pcm_sha256"])
                != (expected[index]["id"], expected[index]["pcm_sha256"])
            ):
                problems.append(f"Clip identity or order differs from manifest at row {index + 1}.")
                break
            rows.append(row)
    missing = len(expected) - len(rows)
    if missing:
        problems.append(f"{missing} clip record(s) missing or unverified.")
    if summary.get("failure"):
        problems.append(summary["failure"])
    if any(row["status"] != "ok" for row in rows):
        problems.append("One or more clips failed or were not run. See clips.jsonl for IDs and errors.")
    return rows, summary, problems


def example(rows):
    if not rows:
        return ["No successful clip is available for an example."]
    errors = [
        row for row in rows if row["status"] == "ok" and row["errors"]["word_edits"] > 0
    ]
    if not errors:
        return ["No word-level error in the first available sweep."]
    row = errors[0]
    return [
        f"First clip with a word-level error in the first available sweep, `{row['id']}`.",
        "",
        f"- Reference — {row['reference']}",
        f"- Hypothesis — {row['hypothesis']}",
        f"- After normalization the word edit distance is {row['errors']['word_edits']} and "
        f"the character edit distance is {row['errors']['char_edits']}.",
    ]


def make_report(run_dir, out):
    run = json.loads((run_dir / "run.json").read_text())
    manifest, digest = read_manifest(run_dir / "manifest.json")
    if run["mode"] != "benchmark" or run["manifest_sha256"] != digest:
        raise ValueError("report expects a benchmark run with its original manifest")
    expected = manifest["evaluation"]
    machine = run["machine"]
    duration = sum(clip["samples"] for clip in expected) / SAMPLE_RATE
    source = manifest["source"]
    lines = [
        "# Kinyarwanda Whisper CPU thread comparison",
        "",
        f"{machine['cpu']} ({machine['model']}, {machine['architecture']}) running "
        f"macOS {machine['macos']} ({machine['macos_build']}). "
        f"Sample of {len(expected)} clips, {duration:.2f} seconds total. "
        f"Dataset split `{source['split']}`. [{source['repo_id']}]({source['url']})",
        "",
        f"Manifest SHA-256 `{digest}`",
        "",
        "| Sweep | Threads reported | OK / expected | Failed | Not run | Missing | WER | CER | "
        "Decode RTF | Clip RTF | Median clip s | Load s | Peak RSS MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sweeps = []
    problems_by_sweep = []
    for index, threads in enumerate(run["schedule"], 1):
        entry = run["workers"][index - 1] if index <= len(run["workers"]) else None
        name = f"sweep-{index:02d}-t{threads}"
        rows, summary, problems = read_worker(run_dir / name, entry, expected, digest)
        if problems:
            problems_by_sweep.append((name, problems))
        scores = summarize(rows)
        sweeps.append((rows, summary, scores))
        lines.append(
            f"| {name} | {summary.get('threads_reported') or '—'} | "
            f"{scores['succeeded']} / {len(expected)} | {scores['failed']} | {scores['not_run']} | "
            f"{len(expected) - len(rows)} | {number(scores['wer'], scale=100, digits=2, suffix='%')} | "
            f"{number(scores['cer'], scale=100, digits=2, suffix='%')} | {number(scores['decode_rtf'])} | "
            f"{number(scores['clip_rtf'])} | {number(scores['median_clip_latency_s'])} | "
            f"{number(summary.get('load_s'))} | {number(summary.get('peak_rss_bytes'), scale=1/MIB, digits=1)} |"
        )
    lines += [
        "",
        "WER, CER and latency use successful clip records. WER and CER divide total edit counts "
        "by total reference units. Each RTF divides total measured seconds by total scored audio seconds. "
        "Clip timing includes staged WAV read, feature extraction, generation and text decoding. "
        "Peak RSS is the Darwin worker process lifetime high-water mark and includes loading and warm-up.",
        "",
        "## Comparability and transcript agreement",
        "",
    ]
    if problems_by_sweep:
        for name, problems in problems_by_sweep:
            lines += [f"- `{name}` — {problem}" for problem in problems]
        lines += ["", "The matched comparison requires complete sweeps."]
    else:
        first_rows, first_summary, _ = sweeps[0]
        signatures = [tuple(summary[key] for key in COMPARABLE_FIELDS) for _, summary, _ in sweeps]
        if any(signature != signatures[0] for signature in signatures[1:]):
            lines.append("Model or runtime settings differ across sweeps. Matched comparison omitted.")
        else:
            prefix = ", ".join(str(token) for token in first_summary["prefix_ids"])
            lines += [
                f"Checkpoint `{first_summary['model']}@{first_summary['model_revision']}`. "
                f"Verified prefix `{prefix}`.",
                "",
            ]
            for index, (rows, _, _) in enumerate(sweeps[1:], 2):
                raw = sum(left["hypothesis"] == right["hypothesis"] for left, right in zip(first_rows, rows))
                normalized = sum(
                    left["normalized_hypothesis"] == right["normalized_hypothesis"]
                    for left, right in zip(first_rows, rows)
                )
                name = f"sweep-{index:02d}-t{run['schedule'][index - 1]}"
                lines.append(f"- `{name}` vs first sweep — {raw}/{len(expected)} raw and "
                             f"{normalized}/{len(expected)} normalized matches.")
                for left, right in zip(first_rows, rows):
                    if left["hypothesis"] != right["hypothesis"]:
                        lines.append(
                            f"  - `{left['id']}` — first «{left['hypothesis']}», current «{right['hypothesis']}»."
                        )
    first_observed = next((rows for rows, _, stats in sweeps if stats["succeeded"]), [])
    lines += ["", "## Error example", "", *example(first_observed), ""]
    with out.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    print(out)
