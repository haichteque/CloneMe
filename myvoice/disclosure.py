"""Write generated audio with an embedded AI-generation disclosure."""

from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from myvoice import config


def disclosure_filename(text: str, prefix: str = "myvoice-ai-generated") -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")[:32] or "speech"
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{prefix}_{slug}_{stamp}.wav"


def write_disclosed_wav(path: str | Path, wav: np.ndarray, sr: int, *, model: str = "XTTS-v2") -> Path:
    """Save 16-bit PCM WAV with RIFF INFO tags declaring the audio as AI-generated."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    with sf.SoundFile(str(path), "w", samplerate=sr, channels=1, subtype="PCM_16", format="WAV") as f:
        f.title = "AI-generated speech"
        f.comment = config.DISCLOSURE_TEXT
        f.software = f"MyVoice AI ({model})"
        f.date = _dt.date.today().isoformat()
        f.write(wav)
    return path


def read_disclosure(path: str | Path) -> dict[str, str]:
    with sf.SoundFile(str(path)) as f:
        return {k: v for k, v in f.copy_metadata().items() if v}
