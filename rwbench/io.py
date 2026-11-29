import hashlib
import json
import re
import wave
from pathlib import Path

SAMPLE_RATE = 16_000
MODEL = "DigitalUmuganda/whisper_small_kinyarwanda"
MODEL_REV = "e29a6667dc1dad18ae9c2177492cd0022c6e5ad5"
WEIGHTS_SHA256 = "57b4385fc0b6df600c35de74aeec2f11747f0c6ad31393c1ff64447e67389146"
MODEL_FILES = [
    "config.json",
    "merges.txt",
    "normalizer.json",
    "preprocessor_config.json",
    "pytorch_model.bin",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.json",
]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def model_path(*, local_only):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        MODEL,
        revision=MODEL_REV,
        allow_patterns=MODEL_FILES,
        local_files_only=local_only,
    )


def stage_model():
    snapshot = Path(model_path(local_only=False))
    with (snapshot / "pytorch_model.bin").open("rb") as weights:
        actual = hashlib.file_digest(weights, "sha256").hexdigest()
    if actual != WEIGHTS_SHA256:
        raise ValueError(f"checkpoint SHA-256 mismatch: {actual}")
    print(f"{snapshot}\nWeights SHA-256 {actual}")


def read_manifest(path):
    content = path.read_bytes()
    manifest = json.loads(content)
    if manifest["schema_version"] != 1 or manifest["sample_rate_hz"] != SAMPLE_RATE:
        raise ValueError("manifest must use schema 1 and 16 kHz audio")
    clips = manifest["evaluation"]
    if not clips:
        raise ValueError("manifest has no evaluation clips")
    seen = set()
    for clip in [manifest["warmup"], *clips]:
        clip_id = clip["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", clip_id) or clip_id in seen:
            raise ValueError(f"invalid or duplicate clip ID: {clip_id!r}")
        seen.add(clip_id)
        if not isinstance(clip["samples"], int) or not 0 < clip["samples"] <= 30 * SAMPLE_RATE:
            raise ValueError(f"{clip_id}: expected at most 30 seconds of audio")
        if not re.fullmatch(r"[0-9a-f]{64}", clip["pcm_sha256"]):
            raise ValueError(f"{clip_id}: invalid PCM SHA-256")
        if not isinstance(clip["reference"], str) or not clip["reference"].strip():
            raise ValueError(f"{clip_id}: expected a nonempty reference")
    return manifest, sha256(content)


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (
            1, 2, SAMPLE_RATE, "NONE"
        ):
            raise ValueError(f"{Path(path).name}: expected mono 16 kHz signed 16-bit PCM WAV")
        pcm = wav.readframes(wav.getnframes())
        if len(pcm) != 2 * wav.getnframes():
            raise ValueError(f"{Path(path).name}: truncated WAV")
    return pcm
