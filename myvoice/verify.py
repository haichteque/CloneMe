"""Run-on detection for the XTTS-v2 Hindi model (used for Urdu).

The Hindi model occasionally fails to stop and babbles extra syllables after a sentence. In our tests on 30 Urdu
generations, ending sentences with "." cut this from 33% to 13% of outputs. This guard catches the rest.
Each segment is transcribed with Whisper (in Hindi, so it compares Devanagari with Devanagari). A transcript
much longer than the text means the model ran on:

* 4 of 4 confirmed runaways had a length ratio of 1.58–2.21.
* Clean outputs were at 0.92–1.23.

The engine then regenerates that segment with a new seed.
"""

from __future__ import annotations

import logging
import threading

import librosa
import numpy as np

logger = logging.getLogger(__name__)

RUNON_RATIO = 1.4


def _letters(text: str) -> str:
    return "".join(c for c in text if c.isalpha() or "ऀ" <= c <= "ॿ")


class RunOnGuard:
    """Callable ``guard(wav, sr, expected_text, language) -> length ratio`` (≈1.0 when nothing extra was said)."""

    def __init__(self, model_name: str = "openai/whisper-small", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._pipe = None
        self._lock = threading.Lock()

    def _asr(self):
        with self._lock:
            if self._pipe is None:
                import torch
                from transformers import pipeline

                logger.info("Loading run-on guard ASR (%s)", self.model_name)
                cuda = self.device.startswith("cuda")
                self._pipe = pipeline(
                    "automatic-speech-recognition", model=self.model_name, device=0 if cuda else -1,
                    dtype=torch.float16 if cuda else torch.float32,
                )
            return self._pipe

    def transcribe(self, wav: np.ndarray, sr: int, language: str = "hi") -> str:
        lang = {"hi": "hindi", "ur": "urdu", "en": "english"}.get(language, language)
        y16 = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=sr, target_sr=16000)
        out = self._asr()({"raw": y16, "sampling_rate": 16000}, generate_kwargs={"language": lang, "task": "transcribe"})
        return out["text"]

    def __call__(self, wav: np.ndarray, sr: int, expected_text: str, language: str = "hi") -> float:
        expected = _letters(expected_text)
        if not expected:
            return 1.0
        return len(_letters(self.transcribe(wav, sr, language))) / len(expected)


_GUARD: RunOnGuard | None = None


def get_guard(device: str = "cpu") -> RunOnGuard:
    global _GUARD
    if _GUARD is None:
        _GUARD = RunOnGuard(device=device)
    return _GUARD
