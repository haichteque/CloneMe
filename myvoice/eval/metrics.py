"""Objective metrics for generated speech.

* **SECS** (speaker-encoder cosine similarity): WavLM-Base-Plus-SV x-vectors, an encoder that is
  independent of XTTS's own speaker encoder, so the score is not self-referential.
* **WER / CER**: Whisper transcription of the output against the input text (intelligibility).
* **UTMOS**: UTMOS22-strong predicted MOS (1–5), a proxy for naturalness.
"""

from __future__ import annotations

import logging
import math
import re
from functools import cached_property

import librosa
import numpy as np
import torch

logger = logging.getLogger(__name__)

SV_MODEL = "microsoft/wavlm-base-plus-sv"


def _to16k(y: np.ndarray, sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    return y if sr == 16000 else librosa.resample(y, orig_sr=sr, target_sr=16000)


class SpeakerSimilarity:
    def __init__(self, device: str = "cpu", model_name: str = SV_MODEL):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = WavLMForXVector.from_pretrained(model_name).to(device).eval()

    @torch.inference_mode()
    def embed(self, y: np.ndarray, sr: int, window_s: float = 10.0) -> np.ndarray:
        """L2-normalised x-vector; long audio is embedded in windows and averaged."""
        y16 = _to16k(y, sr)
        win = int(window_s * 16000)
        segs = [y16[i : i + win] for i in range(0, max(y16.size, 1), win)]
        segs = [s for s in segs if s.size >= 16000] or [y16]
        embs = []
        for s in segs:
            inputs = self.fe(s, sampling_rate=16000, return_tensors="pt").to(self.device)
            e = self.model(**inputs).embeddings[0]
            embs.append(torch.nn.functional.normalize(e, dim=-1))
        m = torch.stack(embs).mean(0)
        return torch.nn.functional.normalize(m, dim=-1).cpu().numpy()

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    def similarity(self, y: np.ndarray, sr: int, ref_emb: np.ndarray) -> float:
        return self.cosine(self.embed(y, sr), ref_emb)


_BASIC_PUNCT = re.compile(r"[^\w\s']")


def basic_normalize(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = _BASIC_PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


class Transcriber:
    def __init__(self, model_name: str = "openai/whisper-base.en", device: str = "cpu"):
        from transformers import pipeline

        self.model_name = model_name
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=0 if device.startswith("cuda") else -1,
            dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        )

    def transcribe(self, y: np.ndarray, sr: int, language: str = "en") -> str:
        kwargs = {}
        if not self.model_name.endswith(".en"):
            kwargs["generate_kwargs"] = {"language": language, "task": "transcribe"}
        out = self.pipe({"raw": _to16k(y, sr), "sampling_rate": 16000}, **kwargs)
        return out["text"].strip()

    def normalize(self, text: str) -> str:
        try:
            return basic_normalize(self.pipe.tokenizer.normalize(text))
        except Exception:
            return basic_normalize(text)

    def error_rates(self, hyp: str, ref: str) -> tuple[float, float]:
        import jiwer

        h, r = self.normalize(hyp), self.normalize(ref)
        if not r:
            return math.nan, math.nan
        return float(jiwer.wer(r, h)), float(jiwer.cer(r, h))


class NaturalnessMOS:
    """UTMOS22-strong via torch.hub (tarepan/SpeechMOS). Scores are NaN if it can't be loaded."""

    def __init__(self, device: str = "cpu"):
        self.device = device

    @cached_property
    def predictor(self):
        try:
            p = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
            return p.to(self.device).eval()
        except Exception as exc:
            logger.warning("UTMOS unavailable (%s); naturalness scores will be NaN", exc)
            return None

    @torch.inference_mode()
    def score(self, y: np.ndarray, sr: int) -> float:
        if self.predictor is None:
            return math.nan
        wav = torch.from_numpy(_to16k(y, sr)).unsqueeze(0).to(self.device)
        return float(self.predictor(wav, 16000).item())


class MetricSuite:
    def __init__(self, device: str = "cpu", asr_model: str = "openai/whisper-base.en", use_mos: bool = True):
        self.device = device
        logger.info("Loading metric models (SV=%s, ASR=%s, MOS=%s)", SV_MODEL, asr_model, use_mos)
        self.sv = SpeakerSimilarity(device)
        self.asr = Transcriber(asr_model, device)
        self.mos = NaturalnessMOS(device) if use_mos else None

    def evaluate(self, y: np.ndarray, sr: int, text: str, ref_emb: np.ndarray, language: str = "en") -> dict:
        hyp = self.asr.transcribe(y, sr, language)
        wer, cer = self.asr.error_rates(hyp, text)
        return {
            "secs": self.sv.similarity(y, sr, ref_emb),
            "wer": wer,
            "cer": cer,
            "utmos": self.mos.score(y, sr) if self.mos else math.nan,
            "transcript": hyp,
        }
