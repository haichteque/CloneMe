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


def test_single_sentence_is_one_inference_call(engine):
    res = engine.synthesize("Hello there.", engine.get_latents(synth_speech(8.0)))
    assert len(engine.fake.inference_calls) == 1 and res.wav.size > 0
