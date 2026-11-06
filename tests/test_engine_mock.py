"""Engine logic tested against a fake XTTS model (no download needed)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from myvoice import config
from myvoice.disclosure import disclosure_filename, read_disclosure, write_disclosed_wav
from myvoice.engine import XTTSEngine, list_finetuned
from tests.conftest import synth_speech


class FakeXtts:
    def __init__(self):
        self.config = SimpleNamespace(gpt_cond_len=6, gpt_cond_chunk_len=6)
        self.cond_calls = 0
        self.inference_calls: list[str] = []

    def get_speaker_embedding(self, audio, sr):
        self.cond_calls += 1
        assert audio.ndim == 2 and sr == config.COND_SR
        return torch.ones(1, 512, 1)

    def get_gpt_cond_latents(self, audio, sr, length, chunk_length):
        return torch.zeros(1, 32, 1024)

    def inference(self, text, language, gpt, spk, **kw):
        assert len(text) <= 250 and not kw["enable_text_splitting"]
        self.inference_calls.append(text)
        n = int(0.05 * config.OUTPUT_SR * len(text.split()))
        return {"wav": np.full(n, 0.1, dtype=np.float32)}


@pytest.fixture
def engine(monkeypatch):
    eng = XTTSEngine(device="cpu")
    fake = FakeXtts()
    monkeypatch.setattr(eng, "get_model", lambda source="pretrained": fake)
    eng.fake = fake
    return eng


def test_latents_are_cached_by_audio(engine):
    ref = synth_speech(8.0)
    a = engine.get_latents(ref)
    b = engine.get_latents(ref.copy())
    assert a is b and engine.fake.cond_calls == 1
    engine.get_latents(synth_speech(8.0, seed=3))
    assert engine.fake.cond_calls == 2


def test_synthesize_chunks_and_joins(engine):
    text = " ".join(["This sentence is about ten words long, give or take."] * 12)
    res = engine.synthesize(text, engine.get_latents(synth_speech(8.0)), seed=1)
    n = len(engine.fake.inference_calls)
    assert n > 1 and res.chunks == engine.fake.inference_calls
    expected = sum(int(0.05 * config.OUTPUT_SR * len(c.split())) for c in res.chunks)
    expected += (n - 1) * int(0.18 * config.OUTPUT_SR)
    assert res.wav.size == expected and res.sample_rate == config.OUTPUT_SR
    assert res.rtf >= 0


def test_synthesize_rejects_empty(engine):
    with pytest.raises(ValueError):
        engine.synthesize("   ", engine.get_latents(synth_speech(8.0)))


def test_list_finetuned(tmp_path):
    good = tmp_path / "my-ft"
    good.mkdir()
    for f in ("config.json", "model.pth", "vocab.json"):
        (good / f).write_text("x")
    (tmp_path / "incomplete").mkdir()
    assert list(list_finetuned(tmp_path)) == ["my-ft"]
    assert list_finetuned(tmp_path / "missing") == {}


def test_disclosure_metadata(tmp_path):
    p = write_disclosed_wav(tmp_path / "o.wav", np.zeros(2400), 24000)
    meta = read_disclosure(p)
    assert "AI-generated" in meta["comment"] and "MyVoice" in meta["software"]
    name = disclosure_filename("Hello, World! This is me.")
    assert name.startswith("myvoice-ai-generated_hello-world-this-is-me") and name.endswith(".wav")


def test_urdu_is_spoken_by_hindi_model(engine, monkeypatch):
    seen = []
    orig = engine.fake.inference

    def spy(text, language, *a, **kw):
        seen.append((text, language))
        return orig(text, language, *a, **kw)

    monkeypatch.setattr(engine.fake, "inference", spy)
    res = engine.synthesize("آج موسم بہت اچھا ہے۔", engine.get_latents(synth_speech(8.0)), language="ur")
    assert seen == [("आज मौसम बहुत अच्छा है.", "hi")]
    assert res.model_language == "hi" and res.model_text == "आज मौसम बहुत अच्छा है."


def test_runon_guard_regenerates_and_keeps_best(engine):
    ratios = iter([2.1, 1.7, 1.05])  # first two attempts "ran on", third is clean
    calls = []

    def guard(wav, sr, text, lang):
        calls.append(lang)
        return next(ratios)

    res = engine.synthesize("آج موسم اچھا ہے۔", engine.get_latents(synth_speech(8.0)), language="ur",
                            seed=3, guard=guard, max_retries=2)
    assert res.retries == 2 and len(engine.fake.inference_calls) == 3 and calls == ["hi"] * 3


def test_runon_guard_gives_up_after_max_retries(engine):
    res = engine.synthesize("آج موسم اچھا ہے۔", engine.get_latents(synth_speech(8.0)), language="ur",
                            guard=lambda *a: 3.0, max_retries=1)
    assert res.retries == 1 and len(engine.fake.inference_calls) == 2 and res.wav.size > 0


def test_no_guard_means_single_attempt(engine):
    res = engine.synthesize("Hello there.", engine.get_latents(synth_speech(8.0)))
    assert res.retries == 0 and len(engine.fake.inference_calls) == 1
