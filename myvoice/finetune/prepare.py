"""Turn long recordings of one speaker into an XTTS fine-tuning dataset.

    python -m myvoice.finetune.prepare --input data/my_voice/finetune --out data/ft_data

Each file is transcribed with faster-whisper (word timestamps), cut into sentence-aligned segments of
1–11 s, and written as 22.05 kHz mono WAVs plus coqui-format ``metadata_train.csv`` /
``metadata_eval.csv`` (columns: audio_file|text|speaker_name). The approach follows the official XTTS
fine-tuning demo, but loads audio through soundfile so it does not depend on FFmpeg/torchcodec.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np

from myvoice import config
from myvoice.audio import load_audio, normalize_loudness, save_wav

logger = logging.getLogger("myvoice.finetune.prepare")

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm", ".opus"}
SR = config.COND_SR
MAX_SEG_S = 11.0  # XTTS GPT trainer default max_wav_length ≈ 11.6 s
MIN_SEG_S = 1.0


def segment_words(words: list, total_s: float, buffer: float = 0.2) -> list[tuple[float, float, str]]:
    """Group Whisper words into (start, end, text) segments ending at sentence punctuation or MAX_SEG_S."""
    segs: list[tuple[float, float, str]] = []
    cur: list = []
    for i, w in enumerate(words):
        cur.append(w)
        text = "".join(x.word for x in cur).strip()
        dur = cur[-1].end - cur[0].start
        nxt = words[i + 1] if i + 1 < len(words) else None
        ends_sentence = w.word.strip()[-1:] in ".!?"
        would_overflow = nxt is not None and (nxt.end - cur[0].start) > MAX_SEG_S
        if ends_sentence or would_overflow or nxt is None:
            prev_end = words[i - len(cur)].end if i - len(cur) >= 0 else 0.0
            start = max(cur[0].start - buffer, (prev_end + cur[0].start) / 2, 0.0)
            next_start = nxt.start if nxt is not None else total_s
            end = min(w.end + buffer, (w.end + next_start) / 2, total_s)
            if MIN_SEG_S <= end - start <= MAX_SEG_S + 0.5 and len(text) > 2:
                segs.append((start, end, text))
            cur = []
        elif dur > MAX_SEG_S:
            cur = []
    return segs


def prepare(
    input_dir: Path,
    out_dir: Path,
    language: str = "en",
    whisper_model: str = "large-v3",
    speaker: str = "me",
    eval_fraction: float = 0.15,
    seed: int = 0,
) -> dict:
    import torch
    from faster_whisper import WhisperModel

    from myvoice.compat import patch_coqui_audio_io
    from TTS.tts.layers.xtts.tokenizer import multilingual_cleaners

    patch_coqui_audio_io()
    files = sorted(f for f in Path(input_dir).rglob("*") if f.suffix.lower() in AUDIO_EXTS)
    if not files:
        raise SystemExit(f"No audio files found in {input_dir}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute = "float16" if device == "cuda" else "int8"
    logger.info("Loading Whisper %s on %s (%s)", whisper_model, device, compute)
    asr = WhisperModel(whisper_model, device=device, compute_type=compute)

    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str, str]] = []
    total_audio = seg_s = 0.0
    for f in files:
        y = load_audio(f, SR)
        total_s = y.size / SR
        total_audio += total_s
        segments, _ = asr.transcribe(y if SR == 16000 else _to16k(y), language=language, word_timestamps=True,
                                     vad_filter=True)
        words = [w for s in segments for w in (s.words or [])]
        segs = segment_words(words, total_s)
        for j, (start, end, text) in enumerate(segs):
            clip = normalize_loudness(y[int(start * SR) : int(end * SR)])
            name = f"wavs/{f.stem}_{j:05d}.wav"
            save_wav(out_dir / name, clip, SR)
            rows.append((name, multilingual_cleaners(text, language), speaker))
            seg_s += clip.size / SR
        logger.info("%s: %.0f s -> %d segments (total %d)", f.name, total_s, len(segs), len(rows))

    if len(rows) < 10:
        raise SystemExit(f"Only {len(rows)} usable segments; provide more speech (5–20 minutes recommended).")
    random.Random(seed).shuffle(rows)
    n_eval = max(1, int(len(rows) * eval_fraction))
    splits = {"metadata_eval.csv": sorted(rows[:n_eval]), "metadata_train.csv": sorted(rows[n_eval:])}
    for fname, part in splits.items():
        with open(out_dir / fname, "w", encoding="utf-8") as fh:
            fh.write("audio_file|text|speaker_name\n")
            for r in part:
                fh.write("|".join(x.replace("|", " ") for x in r) + "\n")
    info = {"files": len(files), "input_seconds": round(total_audio, 1), "segments": len(rows),
            "segment_seconds": round(seg_s, 1), "train": len(rows) - n_eval, "eval": n_eval, "language": language}
    (out_dir / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    logger.info("Dataset ready: %s", info)
    if seg_s < 120:
        logger.warning("Only %.0f s of segmented speech; fine-tuning works best with ≥ 5 minutes.", seg_s)
    return info


def _to16k(y: np.ndarray) -> np.ndarray:
    import librosa

    return librosa.resample(y, orig_sr=SR, target_sr=16000)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--language", default="en")
    p.add_argument("--whisper", default="large-v3", help="faster-whisper model size (e.g. small, large-v3)")
    p.add_argument("--speaker", default="me")
    p.add_argument("--eval-fraction", type=float, default=0.15)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare(a.input, a.out, a.language, a.whisper, a.speaker, a.eval_fraction)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
