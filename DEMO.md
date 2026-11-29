# Offline transcription smoke test

The smoke test runs one real Kinyarwanda clip from Bateesa in a fresh worker at four CPU intra-op threads. In the release check, the attempted TCP connection returned `EPERM`, PyTorch reported four intra-op threads, and the model produced a nonempty transcript. [Smoke evidence](evidence/offline-smoke.json) · [Source dataset](https://huggingface.co/datasets/Bateesa/rw-tts-dataset/tree/94c2d411a30a01e84addae6def3e067b3d26d113)

Install the locked environment and stage the weights and audio using the [README instructions](README.md#set-up-and-run-the-smoke-test). From the repository root, run:

```sh
.venv/bin/python -m rwbench smoke --threads 4 --clip bateesa-train-0-1171 \
  --manifest work/data/manifest.json --audio-dir work/data/audio --out work/demo-t4
```

The successful worker printed this status line, followed by the reference and prediction in the local terminal.

```text
sweep-01-t4: 1/1 clips, 0 failed, 0 not run
```

The worker summary in `work/demo-t4/sweep-01-t4/summary.json` records the network probe and thread counts. The CLI uses a fresh worker and skips the warm-up during this check. The [performance chart](evidence/latency-p90.png) uses the separate, warmed evaluation runs.
