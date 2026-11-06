"""XTTS-v2 inference engine: model loading, speaker conditioning and speech synthesis."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from myvoice import config
from myvoice.text import chunk_text, prepare_for_model

logger = logging.getLogger(__name__)

PRETRAINED = "pretrained"


@dataclass
class SpeakerLatents:
    gpt_cond_latent: torch.Tensor  # [1, 32, 1024]
    speaker_embedding: torch.Tensor  # [1, 512, 1]
    source_hash: str


@dataclass
class SynthesisResult:
    wav: np.ndarray  # float32, mono
    sample_rate: int
    elapsed_s: float
    chunks: list[str]
    model_text: str = ""  # text as the model read it (e.g. Devanagari for Urdu input)
    model_language: str = ""
    retries: int = 0  # segments regenerated because the run-on guard fired

    @property
    def duration_s(self) -> float:
        return self.wav.size / self.sample_rate

    @property
    def rtf(self) -> float:
        """Real-time factor: seconds of compute per second of audio (<1 is faster than real time)."""
        return self.elapsed_s / max(self.duration_s, 1e-6)


def list_finetuned(root: Path | None = None) -> dict[str, Path]:
    """Return {name: dir} for every valid fine-tuned checkpoint folder under ``root``."""
    root = Path(root or config.FINETUNED_DIR)
    found: dict[str, Path] = {}
    if not root.is_dir():
        return found
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if (d / "config.json").is_file() and (d / "model.pth").is_file() and (d / "vocab.json").is_file():
            found[d.name] = d
    return found


def pretrained_checkpoint_dir() -> Path:
    """Download (once) and return the directory holding the pretrained XTTS-v2 files."""
    from TTS.utils.manage import ModelManager

    manager = ModelManager(progress_bar=False)
    target = manager.output_prefix / config.XTTS_MODEL_NAME.replace("/", "--")
    agreed = os.environ.get("COQUI_TOS_AGREED") == "1" or (target / "tos_agreed.txt").is_file()
    if not agreed:
        # ModelManager would otherwise block on an interactive input() prompt.
        raise RuntimeError(
            "XTTS-v2 is licensed under the non-commercial Coqui Public Model License "
            "(https://coqui.ai/cpml). Set COQUI_TOS_AGREED=1 in .env to accept it and download the model."
        )
    _, config_path, _ = manager.download_model(config.XTTS_MODEL_NAME)
    return Path(config_path).parent


class XTTSEngine:
    """Thread-safe wrapper around one or more XTTS-v2 models.

    Models are loaded lazily and cached by source ("pretrained" or a fine-tuned checkpoint name).
    Speaker latents are cached by a hash of the preprocessed reference audio so repeated
    generations with the same voice skip the conditioning step.
    """

    def __init__(self, device: str | None = None, max_cached_models: int = 1, max_cached_voices: int = 32):
        from myvoice.compat import patch_coqui_audio_io

        patch_coqui_audio_io()
        config.configure_torch_threads()
        self.device = device or config.get_device()
        self._models: OrderedDict[str, object] = OrderedDict()
        self._latents: OrderedDict[tuple[str, str], SpeakerLatents] = OrderedDict()
        self._max_models = max_cached_models
        self._max_voices = max_cached_voices
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- models
    def available_models(self) -> list[str]:
        return [PRETRAINED, *list_finetuned().keys()]

    def _resolve_dir(self, source: str) -> Path:
        if source == PRETRAINED:
            return pretrained_checkpoint_dir()
        p = Path(source)
        if p.is_dir():
            return p
        ft = list_finetuned()
        if source in ft:
            return ft[source]
        raise ValueError(f"Unknown model '{source}'. Available: {self.available_models()}")

    def get_model(self, source: str = PRETRAINED):
        with self._lock:
            if source in self._models:
                self._models.move_to_end(source)
                return self._models[source]
            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models.xtts import Xtts

            ckpt_dir = self._resolve_dir(source)
            logger.info("Loading XTTS model '%s' from %s on %s", source, ckpt_dir, self.device)
            t0 = time.perf_counter()
            cfg = XttsConfig()
            cfg.load_json(str(ckpt_dir / "config.json"))
            model = Xtts(cfg)
            model.load_checkpoint(cfg, checkpoint_dir=str(ckpt_dir), eval=True, use_deepspeed=False)
            model.to(self.device)
            logger.info("Model '%s' loaded in %.1fs", source, time.perf_counter() - t0)
            while len(self._models) >= self._max_models:
                _, old = self._models.popitem(last=False)
                del old
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()
            self._models[source] = model
            return model

    # ---------------------------------------------------------------- conditioning
    @staticmethod
    def hash_audio(y: np.ndarray) -> str:
        return hashlib.sha1(np.ascontiguousarray(y, dtype=np.float32).tobytes()).hexdigest()[:16]

    def get_latents(self, ref_audio: np.ndarray, source: str = PRETRAINED, sr: int = config.COND_SR) -> SpeakerLatents:
        """Compute (or fetch cached) speaker latents from a preprocessed mono reference clip."""
        h = self.hash_audio(ref_audio)
        key = (source, h)
        with self._lock:
            if key in self._latents:
                self._latents.move_to_end(key)
                return self._latents[key]
            model = self.get_model(source)
            audio = torch.from_numpy(np.ascontiguousarray(ref_audio, dtype=np.float32)).unsqueeze(0)
            audio = audio[:, : int(sr * config.MAX_REF_SECONDS)].to(self.device)
            with torch.inference_mode():
                spk = model.get_speaker_embedding(audio, sr)
                gpt = model.get_gpt_cond_latents(
                    audio, sr, length=model.config.gpt_cond_len, chunk_length=model.config.gpt_cond_chunk_len
                )
            lat = SpeakerLatents(gpt_cond_latent=gpt, speaker_embedding=spk, source_hash=h)
            self._latents[key] = lat
            while len(self._latents) > self._max_voices:
                self._latents.popitem(last=False)
            return lat

    # ---------------------------------------------------------------- synthesis
    def synthesize(
        self,
        text: str,
        latents: SpeakerLatents,
        *,
        language: str = "en",
        source: str = PRETRAINED,
        temperature: float = 0.7,
        speed: float = 1.0,
        top_p: float = 0.85,
        top_k: int = 50,
        repetition_penalty: float = 10.0,
        seed: int | None = None,
        gap_s: float = 0.18,
        progress=None,
        guard=None,
        guard_threshold: float = 1.4,
        max_retries: int = 2,
    ) -> SynthesisResult:
        """Synthesise ``text`` in the voice described by ``latents``.

        ``guard(wav, sr, chunk_text, model_language) -> ratio`` optionally checks each segment (see
        ``myvoice.verify.RunOnGuard``). A segment whose ratio exceeds ``guard_threshold`` is regenerated with a
        new seed, up to ``max_retries`` times, and the candidate closest to ratio 1.0 is kept.
        """
        model_text, model_lang = prepare_for_model(text, language)
        chunks = chunk_text(model_text, model_lang)
        if not chunks:
            raise ValueError("Please enter some text to speak.")
        with self._lock:
            model = self.get_model(source)
            if seed is not None:
                torch.manual_seed(int(seed))
                np.random.seed(int(seed) % (2**32))
            gap = np.zeros(int(gap_s * config.OUTPUT_SR), dtype=np.float32)
            pieces: list[np.ndarray] = []
            retries = 0
            t0 = time.perf_counter()
            for i, chunk in enumerate(chunks):
                if progress is not None:
                    progress((i, len(chunks)), desc=f"Generating sentence {i + 1}/{len(chunks)}")
                best_wav, best_score = None, float("inf")
                for attempt in range(1 + (max_retries if guard is not None else 0)):
                    if attempt > 0:
                        retries += 1
                        if seed is not None:
                            torch.manual_seed(int(seed) + 7919 * attempt + i)
                        if progress is not None:
                            progress((i, len(chunks)), desc=f"Sentence {i + 1} ran on, regenerating ({attempt}/{max_retries})")
                    out = model.inference(
                        chunk,
                        model_lang,
                        latents.gpt_cond_latent,
                        latents.speaker_embedding,
                        temperature=temperature,
                        speed=speed,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        enable_text_splitting=False,
                    )
                    cand = np.asarray(out["wav"], dtype=np.float32).reshape(-1)
                    if guard is None:
                        best_wav = cand
                        break
                    ratio = guard(cand, config.OUTPUT_SR, chunk, model_lang)
                    score = abs(ratio - 1.0)
                    logger.info("chunk %d attempt %d: transcript/text length ratio %.2f", i, attempt, ratio)
                    if score < best_score:
                        best_wav, best_score = cand, score
                    if ratio <= guard_threshold:
                        break
                wav = best_wav
                if pieces:
                    pieces.append(gap)
                pieces.append(wav)
            elapsed = time.perf_counter() - t0
        return SynthesisResult(
            wav=np.concatenate(pieces), sample_rate=config.OUTPUT_SR, elapsed_s=elapsed, chunks=chunks,
            model_text=model_text, model_language=model_lang, retries=retries,
        )

    def clone(self, text: str, ref_audio: np.ndarray, **kwargs) -> SynthesisResult:
        """Convenience: conditioning + synthesis in one call."""
        source = kwargs.get("source", PRETRAINED)
        return self.synthesize(text, self.get_latents(ref_audio, source=source), **kwargs)


_DEFAULT_ENGINE: XTTSEngine | None = None


def get_engine() -> XTTSEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = XTTSEngine()
    return _DEFAULT_ENGINE
