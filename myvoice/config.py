"""Central configuration: paths, environment and device selection."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from the project root (no-op if it does not exist, e.g. on Kaggle).
load_dotenv(PROJECT_ROOT / ".env", override=False)

XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

# Sample rates used by XTTS-v2.
COND_SR = 22050  # conditioning / reference audio
OUTPUT_SR = 24000  # generated audio

# Reference-audio constraints (seconds).
MIN_REF_SECONDS = 3.0
RECOMMENDED_MIN_REF_SECONDS = 6.0
MAX_REF_SECONDS = 30.0

MAX_TEXT_CHARS = 1000

DATA_DIR = PROJECT_ROOT / "data"
MY_VOICE_DIR = DATA_DIR / "my_voice"
CACHE_DIR = DATA_DIR / "cache"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FINETUNED_DIR = Path(os.environ.get("MYVOICE_FINETUNED_DIR", PROJECT_ROOT / "models" / "finetuned"))

# Languages offered in the UI. English and Urdu are supported; the other XTTS-v2 languages are "experimental".
# Urdu is not an XTTS language: its text is transliterated to Devanagari and spoken by the Hindi model
# (spoken Urdu and Hindi are the same Hindustani language). See myvoice/urdu.py.
LANGUAGES = {
    "en": "English",
    "ur": "Urdu",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "pl": "Polish",
    "tr": "Turkish",
    "ru": "Russian",
    "nl": "Dutch",
    "cs": "Czech",
    "ar": "Arabic",
    "zh-cn": "Chinese",
    "ja": "Japanese",
    "hu": "Hungarian",
    "ko": "Korean",
    "hi": "Hindi",
}

SUPPORTED_LANGUAGES = {"en", "ur"}
# UI language → language code passed to XTTS.
MODEL_LANGUAGE = {"ur": "hi"}

DISCLOSURE_TEXT = "AI-generated speech created with MyVoice AI (XTTS-v2). Not a real recording."


def get_device() -> str:
    """Return 'cuda' when available (or forced via MYVOICE_DEVICE), else 'cpu'."""
    forced = os.environ.get("MYVOICE_DEVICE")
    if forced:
        return forced
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def configure_torch_threads() -> None:
    """Use all physical cores on CPU unless overridden."""
    import torch

    threads = os.environ.get("MYVOICE_CPU_THREADS")
    if threads:
        torch.set_num_threads(int(threads))
