"""Compatibility shims for coqui-tts.

From PyTorch 2.9, ``torchaudio.load`` delegates to torchcodec, which needs FFmpeg shared libraries
at runtime. Those are often missing on Windows. XTTS only uses ``torchaudio.load`` inside
``TTS.tts.models.xtts.load_audio`` (reference audio and the fine-tuning dataset), so we replace that
function with a soundfile/librosa implementation that behaves the same and has no FFmpeg dependency.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)

_PATCHED = False


def _load_audio_soundfile(audiopath, sampling_rate: int) -> torch.Tensor:
    from myvoice.audio import load_audio

    y = load_audio(audiopath, sr=sampling_rate)
    audio = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).unsqueeze(0)
    audio.clip_(-1, 1)
    return audio


def patch_coqui_audio_io() -> None:
    """Idempotently patch XTTS's audio loader (inference and trainer dataset)."""
    global _PATCHED
    if _PATCHED:
        return
    import TTS.tts.models.xtts as xtts_mod

    xtts_mod.load_audio = _load_audio_soundfile
    try:
        import TTS.tts.layers.xtts.trainer.dataset as ds_mod

        ds_mod.load_audio = _load_audio_soundfile
    except Exception as exc:  # pragma: no cover - trainer deps optional
        logger.debug("XTTS trainer dataset not patched: %s", exc)
    _PATCHED = True
