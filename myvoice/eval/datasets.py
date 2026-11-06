"""Speaker data for experiments: LibriSpeech test-clean speakers and the user's own recordings.

Every speaker is reduced to two signals at 22.05 kHz:

* ``reference_pool`` – ≥ 30 s of clean speech; cropped to each tested duration and degraded.
* ``heldout`` – different speech by the same speaker, never shown to the model. Ground truth for
  speaker-similarity scoring.
"""

from __future__ import annotations

import logging
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

from myvoice import config
from myvoice.audio import load_audio

logger = logging.getLogger(__name__)

LIBRISPEECH_URLS = [
    "https://www.openslr.org/resources/12/test-clean.tar.gz",
    "https://us.openslr.org/resources/12/test-clean.tar.gz",
    "https://openslr.trmal.net/resources/12/test-clean.tar.gz",
]
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm", ".opus"}


@dataclass
class Speaker:
    id: str
    source: str  # "librispeech" | "own"
    gender: str  # "F" | "M" | "?"
    reference_pool: np.ndarray
    heldout: np.ndarray
    sr: int = config.COND_SR

    @property
    def label(self) -> str:
        return f"{self.source}:{self.id}"


def _concat_speech(signals: list[np.ndarray], sr: int, gap_s: float = 0.25) -> np.ndarray:
    gap = np.zeros(int(gap_s * sr), dtype=np.float32)
    out: list[np.ndarray] = []
    for y in signals:
        t, _ = librosa.effects.trim(y, top_db=35)
        if t.size:
            if out:
                out.append(gap)
            out.append(t.astype(np.float32))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def split_pool_heldout(
    signals: list[np.ndarray], sr: int, pool_s: float, heldout_s: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Assign whole utterances to the reference pool until ``pool_s`` is reached, the rest to held-out."""
    pool, held = [], []
    pool_len = held_len = 0.0
    for y in signals:
        if pool_len < pool_s:
            pool.append(y)
            pool_len += y.size / sr
        elif held_len < heldout_s:
            held.append(y)
            held_len += y.size / sr
        else:
            break
    if len(signals) == 1 or not held:
        # A single long recording: split it in time instead.
        full = _concat_speech(signals, sr)
        cut = int(pool_s * sr)
        if full.size < cut + int(min(heldout_s, 8.0) * sr):
            return None
        return full[:cut], full[cut : cut + int(heldout_s * sr)]
    p, h = _concat_speech(pool, sr), _concat_speech(held, sr)
    if p.size < int(pool_s * 0.95 * sr) or h.size < int(min(heldout_s, 8.0) * sr):
        return None
    return p, h


# --------------------------------------------------------------------------------------------
# LibriSpeech
# --------------------------------------------------------------------------------------------


def ensure_librispeech(root: Path | None = None) -> Path:
    """Download + extract LibriSpeech test-clean (≈346 MB) once. Returns the test-clean dir."""
    root = Path(root or config.CACHE_DIR)
    target = root / "LibriSpeech" / "test-clean"
    if target.is_dir() and any(target.iterdir()):
        return target
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "test-clean.tar.gz"
    if not archive.is_file():
        last_exc: Exception | None = None
        for url in LIBRISPEECH_URLS:
            try:
                logger.info("Downloading %s", url)
                tmp = archive.with_suffix(".part")
                urllib.request.urlretrieve(url, tmp)
                tmp.replace(archive)
                break
            except Exception as exc:  # try the next mirror
                last_exc = exc
                logger.warning("Download failed from %s: %s", url, exc)
        else:
            raise RuntimeError(f"Could not download LibriSpeech test-clean: {last_exc}")
    logger.info("Extracting %s", archive)
    with tarfile.open(archive, "r:gz") as tf:
        try:
            tf.extractall(root, filter="data")
        except TypeError:  # Python < 3.11.4
            tf.extractall(root)
    return target


def _librispeech_genders(test_clean_dir: Path) -> dict[str, str]:
    speakers_txt = test_clean_dir.parent / "SPEAKERS.TXT"
    genders: dict[str, str] = {}
    if speakers_txt.is_file():
        for line in speakers_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(";"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 3 and parts[2] == "test-clean":
                genders[parts[0]] = parts[1]
    return genders


def librispeech_speakers(
    n_female: int = 3,
    n_male: int = 3,
    pool_s: float = 32.0,
    heldout_s: float = 15.0,
    root: Path | None = None,
    speaker_ids: list[str] | None = None,
) -> list[Speaker]:
    test_clean = ensure_librispeech(root)
    genders = _librispeech_genders(test_clean)
    ids = sorted(p.name for p in test_clean.iterdir() if p.is_dir())
    if speaker_ids:
        ids = [i for i in ids if i in set(map(str, speaker_ids))]
    want = {"F": n_female, "M": n_male}
    got = {"F": 0, "M": 0}
    speakers: list[Speaker] = []
    for spk in ids:
        g = genders.get(spk, "?")
        if not speaker_ids and (g not in want or got[g] >= want[g]):
            continue
        files = sorted((test_clean / spk).rglob("*.flac"))
        # Use longer utterances first; they make cleaner reference/held-out material.
        signals = [load_audio(f, config.COND_SR) for f in files[:40]]
        signals = [s for s in signals if s.size / config.COND_SR >= 2.0]
        split = split_pool_heldout(signals, config.COND_SR, pool_s, heldout_s)
        if split is None:
            continue
        speakers.append(Speaker(id=spk, source="librispeech", gender=g, reference_pool=split[0], heldout=split[1]))
        if g in got:
            got[g] += 1
        if not speaker_ids and got == want:
            break
    return speakers


# --------------------------------------------------------------------------------------------
# User recordings
# --------------------------------------------------------------------------------------------


def own_speakers(root: Path | None = None, pool_s: float = 32.0, heldout_s: float = 15.0) -> list[Speaker]:
    """One speaker per sub-folder of ``data/my_voice/eval`` (loose files there form a speaker named 'me')."""
    root = Path(root or config.MY_VOICE_DIR / "eval")
    if not root.is_dir():
        return []
    groups: dict[str, list[Path]] = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix.lower() in AUDIO_EXTS:
            rel = f.relative_to(root)
            name = rel.parts[0] if len(rel.parts) > 1 else "me"
            groups.setdefault(name, []).append(f)
    speakers = []
    for name, files in groups.items():
        signals = [load_audio(f, config.COND_SR) for f in files]
        split = split_pool_heldout(signals, config.COND_SR, pool_s, heldout_s)
        if split is None:
            total = sum(s.size for s in signals) / config.COND_SR
            logger.warning(
                "Skipping own speaker '%s': %.0f s of audio, need ≥ %.0f s (pool) + ≥ 8 s (held-out).",
                name, total, pool_s,
            )
            continue
        speakers.append(Speaker(id=name, source="own", gender="?", reference_pool=split[0], heldout=split[1]))
    return speakers
