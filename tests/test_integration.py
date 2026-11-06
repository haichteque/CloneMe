"""End-to-end test with the real XTTS-v2 model and a real LibriSpeech speaker.

Run explicitly:  pytest -m slow
"""

import pytest

pytestmark = pytest.mark.slow


def test_zero_shot_clone_is_intelligible_and_similar():
    from myvoice import config
    from myvoice.audio import preprocess
    from myvoice.engine import XTTSEngine
    from myvoice.eval.datasets import librispeech_speakers
    from myvoice.eval.metrics import SpeakerSimilarity, Transcriber

    spk = librispeech_speakers(n_female=1, n_male=0)[0]
    ref = preprocess(spk.reference_pool[: 10 * config.COND_SR], config.COND_SR)

    engine = XTTSEngine(device="cpu")
    text = "Artificial intelligence can help people communicate in their own voice."
    res = engine.synthesize(text, engine.get_latents(ref), seed=0)
    assert res.sample_rate == 24000 and 2.0 < res.duration_s < 15.0

    asr = Transcriber("openai/whisper-base.en")
    wer, _ = asr.error_rates(asr.transcribe(res.wav, res.sample_rate), text)
    assert wer < 0.3

    sv = SpeakerSimilarity()
    target = sv.embed(spk.heldout, config.COND_SR)
    same = sv.similarity(res.wav, res.sample_rate, target)
    other = librispeech_speakers(n_female=0, n_male=1)[0]
    diff = sv.cosine(sv.embed(other.heldout, config.COND_SR), target)
    assert same > diff, (same, diff)
