"""Reference-audio loading, validation, quality analysis and preprocessing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from cloneme import config

logger = logging.getLogger(__name__)


class AudioValidationError(ValueError):
    """Raised when a reference recording cannot be used for voice cloning."""


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------


def _decode_with_av(path: Path) -> tuple[np.ndarray, int]:
    """Decode the first audio stream of any container (mp4, m4a, webm, mov...) via PyAV."""
    import av

    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        sr = int(stream.rate)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=sr)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("no audio decoded")
    return np.concatenate(chunks).astype(np.float32), sr


def load_audio(path: str | Path, sr: int = config.COND_SR) -> np.ndarray:
    """Load any supported audio file as mono float32 at ``sr``.

    soundfile (libsndfile) handles WAV/FLAC/OGG/MP3 without FFmpeg; other containers (mp4, m4a, webm...)
    are decoded with PyAV (bundles FFmpeg), then librosa/audioread (needs FFmpeg on PATH) as a last resort.
    """
    path = Path(path)
    if not path.is_file():
        raise AudioValidationError(f"Audio file not found: {path}")
    try:
        y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
    except Exception:
        try:
            y, file_sr = _decode_with_av(path)
        except Exception:
            try:
                y, file_sr = librosa.load(str(path), sr=None, mono=True)
            except Exception as exc:
                raise AudioValidationError(
                    f"Could not decode '{path.name}'. Use WAV, FLAC, OGG, MP3, M4A or MP4 (or install FFmpeg)."
                ) from exc
    if y.size == 0:
        raise AudioValidationError("The audio file is empty.")
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return np.ascontiguousarray(y, dtype=np.float32)


def save_wav(path: str | Path, y: np.ndarray, sr: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(y, dtype=np.float32), sr, subtype="PCM_16")
    return path


# --------------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------------


@dataclass
class QualityReport:
    duration_s: float
    speech_s: float
    sample_rate: int
    peak: float
    clipping_ratio: float
    snr_db: float
    silence_ratio: float
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def rating(self) -> str:
        if self.errors:
            return "Unusable"
        if len(self.warnings) == 0:
            return "Good"
        if len(self.warnings) == 1:
            return "Fair"
        return "Poor"

    def to_markdown(self) -> str:
        lines = [
            f"**Reference quality: {self.rating}**",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Duration | {self.duration_s:.1f} s (speech ≈ {self.speech_s:.1f} s) |",
            f"| Estimated SNR | {self.snr_db:.0f} dB |",
            f"| Peak level | {20 * np.log10(max(self.peak, 1e-9)):.1f} dBFS |",
            f"| Clipped samples | {self.clipping_ratio * 100:.2f} % |",
            f"| Silence | {self.silence_ratio * 100:.0f} % |",
        ]
        for e in self.errors:
            lines.append(f"\n❌ {e}")
        for w in self.warnings:
            lines.append(f"\n⚠️ {w}")
        return "\n".join(lines)


def _frame_rms(y: np.ndarray, sr: int) -> np.ndarray:
    frame = max(int(0.025 * sr), 1)
    hop = max(int(0.010 * sr), 1)
    if y.size < frame:
        return np.array([np.sqrt(np.mean(y**2) + 1e-12)])
    return librosa.feature.rms(y=y, frame_length=frame, hop_length=hop, center=False)[0]


def estimate_snr_db(y: np.ndarray, sr: int) -> float:
    """Blind SNR estimate from the frame-energy distribution.

    Speech level is the 95th percentile of frame RMS; the noise floor is the 10th percentile
    (pauses between words). The result is clamped to [-10, 60] dB. It is coarse, but it is
    monotonic in the true SNR, which is all the UI warnings and the experiments need.
    """
    rms = _frame_rms(y, sr)
    speech = np.percentile(rms, 95)
    noise = np.percentile(rms, 10)
    if speech <= 1e-6:
        return -10.0
    snr = 20 * np.log10(speech / max(noise, 1e-7))
    return float(np.clip(snr, -10.0, 60.0))


def speech_intervals(y: np.ndarray, top_db: float = 35.0) -> np.ndarray:
    return librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=256)


def analyze(y: np.ndarray, sr: int) -> QualityReport:
    duration = y.size / sr
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    clipping = float(np.mean(np.abs(y) >= 0.999)) if y.size else 0.0
    if peak < 1e-4:
        speech_s = 0.0
    else:
        intervals = speech_intervals(y)
        speech_s = float(sum(e - s for s, e in intervals) / sr)
    silence_ratio = 1.0 - speech_s / duration if duration > 0 else 1.0
    snr = estimate_snr_db(y, sr) if peak >= 1e-4 else -10.0

    rep = QualityReport(
        duration_s=duration,
        speech_s=speech_s,
        sample_rate=sr,
        peak=peak,
        clipping_ratio=clipping,
        snr_db=snr,
        silence_ratio=max(silence_ratio, 0.0),
    )

    if peak < 1e-4 or speech_s < 1.0:
        rep.errors.append("No speech detected. Please upload a recording of someone talking.")
    elif duration < config.MIN_REF_SECONDS:
        rep.errors.append(f"Recording is too short ({duration:.1f} s). Provide at least {config.MIN_REF_SECONDS:.0f} s.")
    else:
        if speech_s < config.RECOMMENDED_MIN_REF_SECONDS:
            rep.warnings.append(
                f"Only ~{speech_s:.0f} s of speech. 10–30 s gives noticeably better voice similarity."
            )
        if duration > config.MAX_REF_SECONDS:
            rep.warnings.append(f"Recording is {duration:.0f} s; only the first {config.MAX_REF_SECONDS:.0f} s will be used.")
        if snr < 15:
            rep.warnings.append(
                f"Background noise is high (SNR ≈ {snr:.0f} dB). Try 'Reduce background noise' or re-record in a quiet room."
            )
        if clipping > 0.001:
            rep.warnings.append("The recording is clipping (too loud). Move further from the microphone.")
        if peak < 0.05:
            rep.warnings.append("The recording is very quiet; it will be normalised but quality may suffer.")
    return rep


# --------------------------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------------------------


def normalize_loudness(y: np.ndarray, target_dbfs: float = -20.0, peak_limit: float = 0.95) -> np.ndarray:
    rms = float(np.sqrt(np.mean(y**2) + 1e-12))
    if rms < 1e-6:
        return y
    gain = 10 ** (target_dbfs / 20) / rms
    out = y * gain
    peak = float(np.max(np.abs(out)))
    if peak > peak_limit:
        out = out * (peak_limit / peak)
    return out.astype(np.float32)


def denoise(y: np.ndarray, sr: int) -> np.ndarray:
    import noisereduce as nr

    return nr.reduce_noise(y=y, sr=sr, stationary=False, prop_decrease=0.9).astype(np.float32)


def preprocess(
    y: np.ndarray,
    sr: int,
    *,
    reduce_noise: bool = False,
    max_seconds: float = config.MAX_REF_SECONDS,
    trim_db: float = 40.0,
) -> np.ndarray:
    """Prepare a reference recording for speaker conditioning.

    Steps: optional spectral-gating noise reduction → leading/trailing silence trim →
    loudness normalisation (−20 dBFS RMS, peak ≤ 0.95) → length cap.
    """
    y = np.asarray(y, dtype=np.float32)
    if reduce_noise:
        y = denoise(y, sr)
    trimmed, _ = librosa.effects.trim(y, top_db=trim_db)
    if trimmed.size >= int(0.5 * sr):
        y = trimmed
    y = normalize_loudness(y)
    max_len = int(max_seconds * sr)
    if y.size > max_len:
        y = y[:max_len]
    return y


def prepare_reference(
    path: str | Path,
    *,
    reduce_noise: bool = False,
    sr: int = config.COND_SR,
) -> tuple[np.ndarray, QualityReport]:
    """Load → analyse → preprocess. Raises AudioValidationError if unusable."""
    raw = load_audio(path, sr=sr)
    report = analyze(raw, sr)
    if not report.ok:
        raise AudioValidationError(" ".join(report.errors))
    return preprocess(raw, sr, reduce_noise=reduce_noise), report
