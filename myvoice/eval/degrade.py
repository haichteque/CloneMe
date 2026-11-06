"""Controlled degradations of reference recordings: duration crops, additive noise, band-limiting."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass(frozen=True)
class Condition:
    """One recording-quality condition in the experiment grid."""

    name: str
    noise: str | None = None  # None | "white" | "babble"
    snr_db: float | None = None
    telephone: bool = False
    denoise: bool = False  # apply the app's noise-reduction preprocessing

    @classmethod
    def from_dict(cls, d: dict) -> "Condition":
        return cls(
            name=d["name"],
            noise=d.get("noise"),
            snr_db=d.get("snr_db"),
            telephone=bool(d.get("telephone", False)),
            denoise=bool(d.get("denoise", False)),
        )


def crop(y: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    n = int(round(seconds * sr))
    if y.size < n:
        raise ValueError(f"Reference pool too short: {y.size / sr:.1f}s < {seconds}s")
    return y[:n].copy()


def power(y: np.ndarray) -> float:
    return float(np.mean(np.asarray(y, dtype=np.float64) ** 2))


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Return clean + noise scaled so that 10·log10(P_clean / P_noise) == snr_db exactly."""
    if noise.size < clean.size:
        reps = int(np.ceil(clean.size / max(noise.size, 1)))
        noise = np.tile(noise, reps)
    noise = noise[: clean.size].astype(np.float64)
    pc, pn = power(clean), power(noise)
    if pn <= 0:
        return clean.copy()
    scale = np.sqrt(pc / (pn * 10 ** (snr_db / 10)))
    out = clean.astype(np.float64) + scale * noise
    peak = np.max(np.abs(out))
    if peak > 0.99:  # keep the SNR, avoid clipping
        out *= 0.99 / peak
    return out.astype(np.float32)


def white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n).astype(np.float32)


def babble_noise(n: int, sources: list[np.ndarray], rng: np.random.Generator, talkers: int = 4) -> np.ndarray:
    """Sum of several other talkers at random offsets, each RMS-normalised: cafeteria-style babble."""
    if not sources:
        raise ValueError("Babble noise needs other speakers' audio")
    acc = np.zeros(n, dtype=np.float64)
    for k in range(talkers):
        src = sources[k % len(sources)]
        if src.size < n:
            src = np.tile(src, int(np.ceil(n / src.size)) + 1)
        start = int(rng.integers(0, max(src.size - n, 1)))
        seg = src[start : start + n].astype(np.float64)
        acc += seg / (np.sqrt(np.mean(seg**2)) + 1e-9)
    return acc.astype(np.float32)


def telephone_band(y: np.ndarray, sr: int) -> np.ndarray:
    """Simulate a narrow-band phone line: 300–3400 Hz band-pass and 8 kHz resampling."""
    sos = butter(6, [300, 3400], btype="bandpass", fs=sr, output="sos")
    band = sosfiltfilt(sos, y).astype(np.float32)
    down = librosa.resample(band, orig_sr=sr, target_sr=8000)
    return librosa.resample(down, orig_sr=8000, target_sr=sr).astype(np.float32)[: y.size]


def apply_condition(
    y: np.ndarray,
    sr: int,
    cond: Condition,
    rng: np.random.Generator,
    babble_sources: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Degrade a clean clip according to ``cond``. Denoising is applied later, in preprocessing."""
    out = y.astype(np.float32)
    if cond.telephone:
        out = telephone_band(out, sr)
    if cond.noise and cond.snr_db is not None:
        if cond.noise == "white":
            noise = white_noise(out.size, rng)
        elif cond.noise == "babble":
            noise = babble_noise(out.size, babble_sources or [], rng)
        else:
            raise ValueError(f"Unknown noise type {cond.noise!r}")
        out = mix_at_snr(out, noise, cond.snr_db)
    return out
