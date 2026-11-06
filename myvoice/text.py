"""Text normalisation and chunking for XTTS.

XTTS-v2 degrades (and warns) on segments longer than ~250 characters for English, so long inputs
are split into sentence-aligned chunks that are synthesised one at a time and concatenated.
"""

from __future__ import annotations

import re
from functools import lru_cache

DEFAULT_CHUNK_CHARS = 240

# Per-language limits used by the XTTS tokenizer (chars). Unknown languages fall back to 200.
CHAR_LIMITS = {
    "en": 250, "de": 253, "fr": 273, "es": 239, "it": 213, "pt": 203, "pl": 224, "zh-cn": 82,
    "ar": 166, "cs": 186, "ru": 182, "nl": 251, "tr": 226, "ja": 71, "hu": 224, "ko": 95, "hi": 150,
}

_PYSBD_LANGS = {"en", "de", "fr", "es", "it", "pl", "ru", "nl", "ar", "ja", "zh-cn", "hi"}


def normalize_text(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


@lru_cache(maxsize=8)
def _segmenter(lang: str):
    import pysbd

    code = "zh" if lang == "zh-cn" else lang
    return pysbd.Segmenter(language=code, clean=False)


def split_sentences(text: str, lang: str = "en") -> list[str]:
    if lang in _PYSBD_LANGS:
        try:
            return [s.strip() for s in _segmenter(lang).segment(text) if s.strip()]
        except Exception:
            pass
    parts = re.split(r"(?<=[.!?。！？])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _split_long(sentence: str, limit: int) -> list[str]:
    """Split a sentence longer than ``limit`` at clause boundaries, then at word boundaries."""
    if len(sentence) <= limit:
        return [sentence]
    pieces: list[str] = []
    clauses = re.split(r"(?<=[,;:—–])\s+", sentence)
    buf = ""
    for clause in clauses:
        if len(clause) > limit:
            if buf:
                pieces.append(buf)
                buf = ""
            words = clause.split(" ")
            cur = ""
            for w in words:
                while len(w) > limit:  # pathological single "word"
                    if cur:
                        pieces.append(cur)
                        cur = ""
                    pieces.append(w[:limit])
                    w = w[limit:]
                cand = f"{cur} {w}".strip()
                if len(cand) > limit:
                    pieces.append(cur)
                    cur = w
                else:
                    cur = cand
            if cur:
                buf = cur
            continue
        cand = f"{buf} {clause}".strip()
        if len(cand) > limit:
            pieces.append(buf)
            buf = clause
        else:
            buf = cand
    if buf:
        pieces.append(buf)
    return [p for p in pieces if p]


def chunk_text(text: str, lang: str = "en", max_chars: int | None = None) -> list[str]:
    """Split ``text`` into chunks of at most ``max_chars`` characters, packing whole sentences."""
    text = normalize_text(text)
    if not text:
        return []
    limit = max_chars or min(DEFAULT_CHUNK_CHARS, CHAR_LIMITS.get(lang, 200))
    chunks: list[str] = []
    buf = ""
    for sent in split_sentences(text, lang):
        for piece in _split_long(sent, limit):
            cand = f"{buf} {piece}".strip()
            if len(cand) <= limit:
                buf = cand
            else:
                if buf:
                    chunks.append(buf)
                buf = piece
    if buf:
        chunks.append(buf)
    return chunks


def prepare_for_model(text: str, language: str) -> tuple[str, str]:
    """Map UI text + language to what XTTS should read: (model_text, model_language).

    Urdu script is transliterated to Devanagari and read by the Hindi model. Other languages pass through.
    """
    from myvoice import config

    if language == "ur":
        from myvoice.urdu import urdu_to_devanagari

        text = urdu_to_devanagari(text)
    model_lang = config.MODEL_LANGUAGE.get(language, language)
    if model_lang == "hi":
        text = _hindi_stop_fix(text)
    return text, model_lang


def _hindi_stop_fix(text: str) -> str:
    """Work around XTTS-v2 Hindi run-on generation.

    With sentences ending in the danda "।", the Hindi model sometimes fails to stop and babbles extra syllables
    after the sentence (4 of 12 generations in our test on Urdu sentences). Ending sentences with "." instead
    stopped it in every case tested, so dandas are replaced and missing final punctuation is added.
    """
    text = text.replace("॥", ".").replace("।", ".").strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text
