"""Urdu → Devanagari transliteration and routing of Urdu text to the XTTS Hindi model."""

import csv
from pathlib import Path

import jiwer
import pytest

from myvoice.text import chunk_text, prepare_for_model
from myvoice.urdu import _transliterate_word, has_urdu, urdu_to_devanagari

DATA = Path(__file__).parent / "data"
_KEEP = set("़्ंँािीुूेैोौ")


def _norm(s: str) -> str:
    """Pronunciation-relevant characters only; spacing ignored (आपको == आप को)."""
    s = s.replace("ँ", "ं")
    return "".join("".join(c for c in s if c.isalpha() or c.isspace() or c in _KEEP).split())


def _cer(path: Path) -> float:
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))
    ref = [_norm(r["devanagari"]) for r in rows]
    hyp = [_norm(urdu_to_devanagari(r["urdu"])) for r in rows]
    return jiwer.cer(ref, hyp)


@pytest.mark.parametrize(
    "urdu, expected",
    [
        ("آپ کیسے ہیں؟", "आप कैसे हैं?"),
        ("میں ٹھیک ہوں، شکریہ۔", "मैं ठीक हूँ, शुक्रिया।"),
        ("پاکستان میں بہت سے لوگ رہتے ہیں۔", "पाकिस्तान में बहुत से लोग रहते हैं।"),  # میں = "in"
        ("مجھے معاف کر دیں، میں دیر سے آیا۔", "मुझे माफ़ कर दें, मैं देर से आया।"),  # میں = "I" after a comma
        ("کیا آپ کل بازار چلیں گے؟", "क्या आप कल बाज़ार चलेंगे?"),  # future tense joined
        ("آج ۲۵ منٹ لگے۔", "आज 25 मिनट लगे।"),  # Urdu digits
        ("Hello دوست, how are you?", "Hello दोस्त, how are you?"),  # mixed scripts
    ],
)
def test_sentences(urdu, expected):
    assert urdu_to_devanagari(urdu) == expected


@pytest.mark.parametrize(
    "word, expected",
    [
        ("بھارت", "भारत"),  # aspirate
        ("کھڑکی", "खड़की"),  # aspirate + retroflex flap with nukta
        ("خبر", "ख़बर"),  # nukta consonants
        ("کمرہ", "कमरा"),  # final he after a consonant is a vowel
        ("لڑکیاں", "लड़कियां"),
        ("عادت", "आदत"),  # initial ain + alif
        ("آئینہ", "आईना"),
    ],
)
def test_letter_rules(word, expected):
    assert _transliterate_word(word) == expected


def test_diacritics_override_lexicon_and_rules():
    assert urdu_to_devanagari("حذیفہ") != "हुज़ैफ़ा"  # unvowelled: the vowels have to be guessed
    assert urdu_to_devanagari("حُذَیفہ") == "हुज़ैफ़ा"  # pesh → u, zabar + ye → ai


def test_inflected_forms_from_stems():
    assert urdu_to_devanagari("لکھیں") == "लिखें"
    assert urdu_to_devanagari("بتائیں") == "बताएँ"
    assert urdu_to_devanagari("سنتے") == "सुनते"


def test_arabic_keyboard_variants_normalised():
    # Arabic yeh/kaf/heh instead of Urdu letters
    assert urdu_to_devanagari("كيا") == urdu_to_devanagari("کیا") == "क्या"


def test_accuracy_on_sentence_sets():
    # Tuning set: the lexicon was refined on it. Held-out set: never tuned on (CER 4.5% when written).
    assert _cer(DATA / "urdu_sentences.tsv") < 0.03
    assert _cer(DATA / "urdu_heldout.tsv") < 0.06


def test_has_urdu():
    assert has_urdu("یہ اردو ہے") and not has_urdu("plain English") and not has_urdu("")


def test_prepare_for_model_routes_urdu_to_hindi():
    text, lang = prepare_for_model("آج موسم بہت اچھا ہے۔", "ur")
    assert lang == "hi" and text == "आज मौसम बहुत अच्छा है."  # danda → "." (Hindi stop fix)
    assert prepare_for_model("آج موسم اچھا ہے", "ur")[0].endswith(".")  # final punctuation added
    assert prepare_for_model("Hello", "en") == ("Hello", "en")


def test_long_urdu_text_chunks_within_hindi_limit():
    text, lang = prepare_for_model("آج کا موسم بہت خوبصورت ہے۔ " * 20, "ur")
    chunks = chunk_text(text, lang)
    assert len(chunks) > 1 and all(len(c) <= 150 for c in chunks)
