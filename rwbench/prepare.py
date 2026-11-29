import hashlib
import subprocess
import tempfile
from pathlib import Path

from .io import SAMPLE_RATE, read_pcm, sha256, write_json

DATASET = "Bateesa/rw-tts-dataset"
REVISION = "94c2d411a30a01e84addae6def3e067b3d26d113"
SHARD = "data/train-00000-of-00002.parquet"
MIN_SECONDS = 2
MAX_SECONDS = 12
RESAMPLE_FILTER = "aresample=resampler=swr:filter_size=32:phase_shift=10:exact_rational=1"


def resample(raw, destination):
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
            "-threads", "1", "-filter_threads", "1", "-f", "wav", "-i", "pipe:0",
            "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-af", RESAMPLE_FILTER,
            "-c:a", "pcm_s16le", "-fflags", "+bitexact", str(destination),
        ],
        input=raw,
        check=True,
    )


def read_candidates(parquet, offsets):
    start = 0
    last = max(offsets)
    for batch in parquet.iter_batches(batch_size=32, columns=["audio", "text", "source", "frequency"]):
        end = start + batch.num_rows
        for offset in sorted(offsets.intersection(range(start, end))):
            yield offset, batch.slice(offset - start, 1).to_pylist()[0]
        start = end
        if start > last:
            break


def prepare(out, count, seed):
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import ParquetFile

    ffmpeg = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    out.mkdir(parents=True)
    audio_dir = out / "audio"
    audio_dir.mkdir()
    file = hf_hub_download(DATASET, SHARD, repo_type="dataset", revision=REVISION)
    parquet = ParquetFile(file)
    shard_rows = parquet.metadata.num_rows

    # Freeze the sample order before running any transcription.
    def rank(index):
        return hashlib.sha256(f"{seed}:{SHARD}:{index}".encode()).digest(), index

    candidate_limit = min(shard_rows, 4 * (count + 1))
    ordered = sorted(range(shard_rows), key=rank)[:candidate_limit]
    candidates = dict(read_candidates(parquet, set(ordered)))
    chosen = []
    with tempfile.TemporaryDirectory(dir=out) as staging:
        staged = Path(staging) / "clip.wav"
        for index in ordered:
            row = candidates[index]
            reference = row["text"]
            if row["source"] != "rw" or not reference or not reference.strip():
                continue
            resample(row["audio"]["bytes"], staged)
            pcm = read_pcm(staged)
            samples = len(pcm) // 2
            if not MIN_SECONDS * SAMPLE_RATE <= samples <= MAX_SECONDS * SAMPLE_RATE:
                staged.unlink()
                continue
            clip_id = f"bateesa-train-0-{index:04d}"
            staged.rename(audio_dir / f"{clip_id}.wav")
            chosen.append({
                "id": clip_id,
                "parquet_file": SHARD,
                "parquet_row_zero_based": index,
                "original_audio_path": row["audio"]["path"],
                "original_rate_hz": row["frequency"],
                "samples": samples,
                "pcm_sha256": sha256(pcm),
                "reference": reference,
            })
            if len(chosen) == count + 1:
                break
    if len(chosen) != count + 1:
        raise ValueError(f"only {len(chosen)} eligible rows for {count + 1} requested clips")

    manifest = {
        "schema_version": 1,
        "sample_rate_hz": SAMPLE_RATE,
        "source": {
            "repo_id": DATASET,
            "revision": REVISION,
            "split": "train",
            "license": "CC BY 4.0",
            "url": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}",
            "parquet_file": SHARD,
            "rows_in_shard": shard_rows,
        },
        "selection": {
            "seed": seed,
            "candidate_limit": candidate_limit,
            "rule": (
                "Rank the first Parquet shard's rows by SHA-256 of UTF-8 seed:parquet_file:zero_based_row "
                "(ties by row). In that order take the first eligible row as warm-up and the next count "
                "eligible rows as ordered evaluation. Eligibility: source 'rw', nonempty text, "
                "2–12 seconds inclusive after resampling."
            ),
        },
        "resampling": {
            "ffmpeg": ffmpeg,
            "filter": RESAMPLE_FILTER,
            "output": "mono 16 kHz signed little-endian 16-bit PCM WAV",
        },
        "warmup": chosen[0],
        "evaluation": chosen[1:],
    }
    write_json(out / "manifest.json", manifest)
    print(f"Staged {count} evaluation clips plus one warm-up in {out}")
