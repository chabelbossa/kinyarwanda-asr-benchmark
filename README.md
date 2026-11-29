# Kinyarwanda speech recognition on Apple Silicon

This benchmark runs Digital Umuganda's Whisper Small locally on a MacBook Pro and measures what changes when PyTorch's CPU thread budget goes from one to four. On 50 short Kinyarwanda clips, four threads cut 90th-percentile latency by 30% with identical transcripts. [Run the offline demo on one real clip](DEMO.md)

![Paired latency chart showing p90 latency of 1.604 seconds with one thread and 1.130 seconds with four. Four threads had the lower p90 in each of four rounds.](evidence/latency-p90.png)

*Apple M3 Pro CPU, one clip at a time after model warm-up. The pooled p90 uses 200 matched observations per setting.*

| Measured on the M3 Pro | 1 intra-op thread | 4 intra-op threads |
| --- | ---: | ---: |
| p90 clip latency | 1.604 s | 1.130 s |
| Peak worker RSS, maximum across sweeps | 1,808.4 MiB | 1,809.0 MiB |
| WER / CER | 9.60% / 1.89% | 9.60% / 1.89% |

**Deployment choice.** Use four intra-op threads for one interactive transcription worker on this Mac. The median matched clip saved 0.466 s, and four threads were faster on 199 of 200 pairs. The latency result describes model inference on staged clips, including WAV reads and feature extraction. [Technical report](REPORT.md) · [Measured aggregates](evidence/comparison.json)

## Set up and run the smoke test

Use native arm64 macOS, uv and FFmpeg. The tested environment used macOS 27.2.1 (26B131), uv 0.11.18 and FFmpeg 9.0.1. The lockfile pins CPython 3.12.13, PyTorch 2.8.0 and Transformers 4.57.3.

```sh
git clone https://github.com/chabelbossa/kinyarwanda-asr-benchmark.git
cd kinyarwanda-asr-benchmark
uv sync --locked
.venv/bin/python -m unittest discover -s tests -v

.venv/bin/python -m rwbench stage-model
.venv/bin/python -m rwbench prepare --count 50 --seed 20261129 --out work/data
.venv/bin/python -m rwbench smoke --threads 4 --clip bateesa-train-0-1171 \
  --manifest work/data/manifest.json --audio-dir work/data/audio --out work/smoke-t4
```

Staging uses the network and the standard Hugging Face cache. Budget about 967 MB for the checkpoint and 575 MB for the Parquet shard on a first download. The smoke worker starts with a macOS network-denial sandbox and verifies the restriction before loading the model from disk. The CLI prints the reference and transcript locally. Use fresh output paths for repeats. [Observed smoke result](DEMO.md)

## Reproduce the evaluation

```sh
printf '%s  %s\n' 35dd4cefa69eb18d2dc6ad427df71ad6fa9559a1ed627ca73d2e246124c53578 work/data/manifest.json | shasum -a 256 -c

.venv/bin/python -m rwbench benchmark --threads 1 4 --rounds 2 \
  --manifest work/data/manifest.json --audio-dir work/data/audio --out work/initial
.venv/bin/python -m rwbench benchmark --threads 4 1 --rounds 2 \
  --manifest work/data/manifest.json --audio-dir work/data/audio --out work/repeat
.venv/bin/python -m rwbench compare --run work/initial --run work/repeat
```

The recorded manifest SHA-256 is `35dd4cefa69eb18d2dc6ad427df71ad6fa9559a1ed627ca73d2e246124c53578`. The manifest records the FFmpeg version and the hashes of the prepared audio. A matching hash confirms the same reference cohort, clip order, resampling metadata and PCM digests. Each pass writes a run summary and per-clip logs in its output directory. The two runs counterbalance the order, with one dedicated warm-up clip per worker. Keep other heavy jobs idle while timing.

The chart uses aggregate statistics exported from the actual measured runs. You can redraw the published chart or export fresh data with `compare --format json`. The JSON includes latency, memory, error rates and agreement counts. Audio, reference text and predictions reside in local working directories. [Chart data](evidence/comparison.json)

```sh
uv run --no-project --python 3.12.13 --with matplotlib==3.10.8 \
  python scripts/plot_latency.py evidence/comparison.json work/latency-p90.png
```

## Scope and credits

These measurements cover an Apple M3 Pro MacBook Pro (Mac15,7, 18 GiB RAM) on AC power and 50 short studio-read clips from one shard of Bateesa's `train` split. Four threads improved p90 in every round, with one individual latency observation favoring a single thread. Quality on spontaneous or noisy speech, overlap with training data, energy use and performance on other hardware remain open. Both clean setup and smoke verification reused the verified local model cache. [Protocol and limitations](REPORT.md)

- **Model** · Digital Umuganda and Mbaza NLP's *Whisper Small Kinyarwanda*, CC BY 4.0. The worker follows the checkpoint's Swahili transcribe-token setup. [Pinned model and authors](https://huggingface.co/DigitalUmuganda/whisper_small_kinyarwanda/tree/e29a6667dc1dad18ae9c2177492cd0022c6e5ad5)
- **Evaluation dataset** · Bateesa's *Rw Tts Dataset* (2025), CC BY 4.0. The preparation script resamples its recordings for this experiment. [Pinned dataset](https://huggingface.co/datasets/Bateesa/rw-tts-dataset/tree/94c2d411a30a01e84addae6def3e067b3d26d113) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
