import fcntl
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from .io import read_manifest, write_json

SANDBOX = "(version 1)(allow default)(deny network*)"
LOCK_NAME = "kinyarwanda-edge-model-run.lock"
PROCESS_MARKERS = (
    "kinyarwanda", "whisper", "faster_whisper", "ctranslate2", "ollama",
    "llama-server", "mlx_lm", "uvicorn", "vllm", "asr_worker",
)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def capture(*command):
    result = subprocess.run(command, text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def conditions():
    process_output = capture("ps", "-ww", "-axo", "pid=,pcpu=,command=")
    matching = []
    if process_output is not None:
        for line in process_output.splitlines():
            pid, cpu, command = line.split(maxsplit=2)
            if int(pid) == os.getpid():
                continue
            # The command itself may contain private paths or credentials.
            markers = [word for word in PROCESS_MARKERS if word in command.lower()]
            if markers:
                matching.append({"pid": int(pid), "cpu_pct": float(cpu), "markers": markers})
    return {
        "utc": timestamp(),
        "load_average_1_5_15m": os.getloadavg(),
        "power_source": capture("pmset", "-g", "batt"),
        "thermal_status": capture("pmset", "-g", "therm"),
        "process_scan_ok": process_output is not None,
        "possible_model_processes": matching,
    }


def run(manifest_path, audio_dir, out, schedule, clip_id=None):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("CPU benchmark execution requires native Apple Silicon macOS")
    manifest, _ = read_manifest(manifest_path)
    if clip_id is not None and clip_id not in {clip["id"] for clip in manifest["evaluation"]}:
        raise ValueError(f"unknown evaluation clip {clip_id!r}")
    lock_path = Path(tempfile.gettempdir()) / LOCK_NAME
    out.mkdir(parents=True)
    shutil.copyfile(manifest_path, out / "manifest.json")
    _, manifest_hash = read_manifest(out / "manifest.json")
    record = {
        "mode": "smoke" if clip_id is not None else "benchmark",
        "manifest_sha256": manifest_hash,
        "machine": {
            "model": capture("sysctl", "-n", "hw.model"),
            "cpu": capture("sysctl", "-n", "machdep.cpu.brand_string"),
            "logical_cpus": capture("sysctl", "-n", "hw.logicalcpu"),
            "performance_cores": capture("sysctl", "-n", "hw.perflevel0.physicalcpu"),
            "efficiency_cores": capture("sysctl", "-n", "hw.perflevel1.physicalcpu"),
            "memory_bytes": capture("sysctl", "-n", "hw.memsize"),
            "architecture": platform.machine(),
            "macos": capture("sw_vers", "-productVersion"),
            "macos_build": capture("sw_vers", "-buildVersion"),
            "python": platform.python_version(),
        },
        "lock": lock_path.name,
        "lock_directory_rule": "Python tempfile.gettempdir()",
        "offline": {
            "sandbox_profile": SANDBOX,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "local_files_only": True,
        },
        "schedule": schedule,
        "clip_id": clip_id,
        "process_scan_markers": PROCESS_MARKERS,
        "workers": [],
    }
    print(f"Waiting for {lock_path} before running {schedule}", flush=True)
    waiting = time.perf_counter()
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record["lock_wait_s"] = time.perf_counter() - waiting
        write_json(out / "run.json", record)
        for index, threads in enumerate(schedule, 1):
            name = f"sweep-{index:02d}-t{threads}"
            directory = out / name
            directory.mkdir()
            worker = {
                "directory": name,
                "threads": threads,
                "before": conditions(),
                "exit_code": None,
            }
            record["workers"].append(worker)
            write_json(out / "run.json", record)
            env = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": str(threads),
                "MKL_NUM_THREADS": str(threads),
                "OPENBLAS_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
            # Start a new runtime for each thread budget. The OS file cache can persist.
            command = [
                "/usr/bin/sandbox-exec", "-p", SANDBOX, sys.executable, "-m", "rwbench", "_worker",
                "--manifest", str(out / "manifest.json"), "--audio-dir", str(audio_dir),
                "--out", str(directory), "--threads", str(threads),
            ]
            if clip_id is not None:
                command += ["--clip", clip_id]
            print(f"{timestamp()} starting {name}", flush=True)
            with (directory / "stderr.log").open("x", encoding="utf-8") as stderr:
                worker["exit_code"] = subprocess.run(
                    command, env=env, stderr=stderr, pass_fds=(lock.fileno(),),
                ).returncode
            worker["after"] = conditions()
            worker["summary_present"] = (directory / "summary.json").is_file()
            write_json(out / "run.json", record)
    return int(any(worker["exit_code"] or not worker["summary_present"] for worker in record["workers"]))
