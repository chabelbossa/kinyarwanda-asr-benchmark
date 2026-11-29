import argparse
import json
import sys
from pathlib import Path

from .io import read_manifest


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def add_inputs(command):
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--audio-dir", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True, help="new output directory")


def main():
    parser = argparse.ArgumentParser(prog="python -m rwbench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stage-model", help="download the pinned checkpoint into the Hugging Face cache")
    prep = commands.add_parser("prepare", help="stage Bateesa audio and freeze the ordered manifest")
    prep.add_argument("--count", type=positive, default=50)
    prep.add_argument("--seed", type=int, default=20261129)
    prep.add_argument("--out", type=Path, required=True, help="new dataset staging directory")
    smoke = commands.add_parser("smoke", help="transcribe one real clip in a fresh offline subprocess")
    add_inputs(smoke)
    smoke.add_argument("--threads", type=positive, required=True)
    smoke.add_argument("--clip", help="evaluation clip ID (default: first clip)")
    full = commands.add_parser("benchmark", help="run repeated offline sweeps with reversed order")
    add_inputs(full)
    full.add_argument("--threads", nargs=2, type=positive, default=[1, 4], metavar=("FIRST", "SECOND"))
    full.add_argument("--rounds", type=positive, default=2)
    report = commands.add_parser("report", help="generate a Markdown comparison from one benchmark run")
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True, help="new Markdown file")
    compare = commands.add_parser("compare", help="compare matched clips from 1-thread and 4-thread sweeps")
    compare.add_argument("--run", type=Path, action="append", required=True, help="benchmark run directory")
    compare.add_argument("--format", choices=("markdown", "json"), default="markdown")
    worker = commands.add_parser("_worker")
    add_inputs(worker)
    worker.add_argument("--threads", type=positive, required=True)
    worker.add_argument("--clip")
    args = parser.parse_args()

    if args.command == "stage-model":
        from .io import stage_model

        stage_model()
    elif args.command == "prepare":
        from .prepare import prepare

        prepare(args.out, args.count, args.seed)
    elif args.command in {"smoke", "benchmark"}:
        from .runner import run

        if args.command == "smoke":
            manifest, _ = read_manifest(args.manifest)
            clip_id = args.clip if args.clip is not None else manifest["evaluation"][0]["id"]
            return run(args.manifest, args.audio_dir, args.out, [args.threads], clip_id)
        first, second = args.threads
        if first == second:
            parser.error("benchmark needs two distinct thread configurations")
        schedule = [
            threads for index in range(args.rounds)
            for threads in ((first, second) if index % 2 == 0 else (second, first))
        ]
        return run(args.manifest, args.audio_dir, args.out, schedule)
    elif args.command == "report":
        from .report import make_report

        make_report(args.run, args.out)
    elif args.command == "compare":
        from .compare import comparison_data, paired_comparison

        if len({path.resolve() for path in args.run}) != len(args.run):
            parser.error("compare needs distinct run directories")
        data = comparison_data(args.run)
        print(json.dumps(data, indent=2) if args.format == "json" else paired_comparison(data))
    else:
        from .worker import sweep

        manifest, digest = read_manifest(args.manifest)
        return sweep(manifest, digest, args.audio_dir, args.out, args.threads, args.clip)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"{type(exc).__name__}: {exc}")
