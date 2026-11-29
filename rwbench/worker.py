import errno
import importlib.metadata
import json
import resource
import socket
import time
from pathlib import Path

from .io import MODEL, MODEL_FILES, MODEL_REV, SAMPLE_RATE, model_path, read_pcm, sha256, write_json
from .metrics import error_counts, normalize, summarize

GENERATION = {
    "return_timestamps": False,
    "return_dict_in_generate": True,
    "do_sample": False,
    "num_beams": 1,
    "use_cache": True,
    "max_new_tokens": 128,
}
SETTINGS = {
    "device": "cpu",
    "model_dtype": "float32",
    "feature_dtype": "float32",
    "batch_size": 1,
    "sample_rate_hz": SAMPLE_RATE,
    "attention": "sdpa",
    "attention_mask": "Whisper processor padding mask",
    "language": "sw",
    "task": "transcribe",
    "prefix_method": "WhisperProcessor.get_decoder_prompt_ids → generation_config.forced_decoder_ids",
    "generation": GENERATION,
}


def confirm_network_denied():
    """Require a policy denial of TCP connect, even when the port is closed."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.settimeout(1)
        result = connection.connect_ex(("127.0.0.1", 9))
    if result not in {errno.EPERM, errno.EACCES}:
        raise RuntimeError(f"expected network policy denial, got TCP connect errno {result}")
    return {"destination": "127.0.0.1:9", "errno": result, "error": errno.errorcode[result]}


def row_for(clip, status, *, error=None):
    return {
        "id": clip["id"],
        "pcm_sha256": clip["pcm_sha256"],
        "duration_s": clip["samples"] / SAMPLE_RATE,
        "reference": clip["reference"],
        "status": status,
        "error": error,
        "latency_s": None,
        "decode_s": None,
        "hypothesis": None,
        "normalized_reference": normalize(clip["reference"]),
        "normalized_hypothesis": None,
        "errors": None,
        "generated_tokens": None,
        "ended_with_eos": None,
    }


def transcribe(clip, audio_dir, infer):
    """Time WAV I/O and inference. Verify identity and score outside those timers."""
    try:
        start = time.perf_counter()
        pcm = read_pcm(audio_dir / f"{clip['id']}.wav")
        read_s = time.perf_counter() - start
        if len(pcm) != 2 * clip["samples"] or sha256(pcm) != clip["pcm_sha256"]:
            raise ValueError("staged PCM differs from manifest")
        start = time.perf_counter()
        hypothesis, decode_s, tokens, ended = infer(pcm)
        latency_s = read_s + (time.perf_counter() - start)
        row = row_for(clip, "ok")
        hypothesis_normalized = normalize(hypothesis)
        return {
            **row,
            "latency_s": latency_s,
            "decode_s": decode_s,
            "hypothesis": hypothesis,
            "normalized_hypothesis": hypothesis_normalized,
            "errors": error_counts(row["normalized_reference"], hypothesis_normalized),
            "generated_tokens": tokens,
            "ended_with_eos": ended,
        }
    except Exception as exc:
        return row_for(clip, "failed", error=f"{type(exc).__name__}: {exc}")


def sweep(manifest, manifest_hash, audio_dir, out, threads, clip_id):
    summary = {
        "manifest_sha256": manifest_hash,
        "model": MODEL,
        "model_revision": MODEL_REV,
        "settings": SETTINGS,
        "threads_requested": threads,
        "threads_reported": None,
        "interop_threads_reported": None,
        "torch_parallel_info": None,
        "load_s": None,
        "network_probe": None,
        "prefix_ids": None,
        "failure": None,
        "warmup": None,
    }
    targets = [clip for clip in manifest["evaluation"] if clip_id is None or clip["id"] == clip_id]
    rows = []
    with (out / "clips.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        try:
            summary["network_probe"] = confirm_network_denied()

            import numpy as np
            import torch

            torch.set_num_threads(threads)
            torch.set_num_interop_threads(1)
            summary["threads_reported"] = torch.get_num_threads()
            summary["interop_threads_reported"] = torch.get_num_interop_threads()
            summary["torch_parallel_info"] = torch.__config__.parallel_info()
            if summary["threads_reported"] != threads or summary["interop_threads_reported"] != 1:
                raise RuntimeError("PyTorch reported unexpected thread settings")
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            packages = ("torch", "transformers", "tokenizers", "numpy", "huggingface-hub", "safetensors")
            summary["dependencies"] = {package: importlib.metadata.version(package) for package in packages}
            snapshot = model_path(local_only=True)
            for filename in MODEL_FILES:
                if not (Path(snapshot) / filename).is_file():
                    raise FileNotFoundError(f"model snapshot lacks {filename}; run stage-model")
            start = time.perf_counter()
            processor = WhisperProcessor.from_pretrained(snapshot, local_files_only=True)
            model = WhisperForConditionalGeneration.from_pretrained(
                snapshot, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
                use_safetensors=False, weights_only=True,
            ).eval()
            summary["load_s"] = time.perf_counter() - start
            if model.device.type != "cpu" or model.dtype != torch.float32:
                raise RuntimeError(f"unexpected model placement/precision: {model.device}, {model.dtype}")
            # This fine-tune expects the Swahili control token to transcribe Kinyarwanda.
            prompt = processor.get_decoder_prompt_ids(language="sw", task="transcribe", no_timestamps=True)
            model.generation_config.forced_decoder_ids = prompt
            model.generation_config.use_cache = GENERATION["use_cache"]
            summary["prefix_ids"] = [model.generation_config.decoder_start_token_id, *(token for _, token in prompt)]
            eos = model.generation_config.eos_token_id

            def infer(pcm):
                samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768)
                inputs = processor(
                    samples, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True,
                )
                # generate runs the encoder and decoder. Decode timing also includes token-to-text.
                start = time.perf_counter()
                with torch.inference_mode():
                    ids = model.generate(
                        inputs.input_features, attention_mask=inputs.attention_mask, **GENERATION,
                    ).sequences
                text = processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                decode_s = time.perf_counter() - start
                tokens = ids[0].tolist()
                if tokens[:len(summary["prefix_ids"])] != summary["prefix_ids"]:
                    raise RuntimeError(f"unexpected generated prefix: {tokens[:len(summary['prefix_ids'])]}")
                return text, decode_s, len(tokens) - len(summary["prefix_ids"]), tokens[-1] == eos

            if clip_id is None:
                summary["warmup"] = transcribe(manifest["warmup"], audio_dir, infer)
                if summary["warmup"]["status"] != "ok":
                    raise RuntimeError("warm-up failed")
        except Exception as exc:
            summary["failure"] = f"{type(exc).__name__}: {exc}"

        for clip in targets:
            if summary["failure"]:
                row = row_for(clip, "not_run", error=summary["failure"])
            else:
                row = transcribe(clip, audio_dir, infer)
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary.update(summarize(rows))
    summary["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary["peak_rss_scope"] = "Darwin worker process lifetime (ru_maxrss bytes)"
    write_json(out / "summary.json", summary)
    print(
        f"{out.name}: {summary['succeeded']}/{len(targets)} clips, "
        f"{summary['failed']} failed, {summary['not_run']} not run",
        flush=True,
    )
    if clip_id is not None and rows[0]["status"] == "ok":
        print(f"Reference   {rows[0]['reference']}\nTranscript  {rows[0]['hypothesis']}", flush=True)
    return 1 if summary["failed"] or summary["not_run"] else 0
