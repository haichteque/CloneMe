import numpy as np
import pytest
import soundfile as sf

from myvoice import audio
from myvoice.eval.degrade import mix_at_snr
from tests.conftest import synth_speech


def test_load_resamples_and_downmixes(tmp_path):
    y = synth_speech(4.0, sr=44100)
    p = tmp_path / "s.wav"
    sf.write(p, np.stack([y, y], axis=1), 44100)
    out = audio.load_audio(p, sr=22050)
    assert out.ndim == 1 and abs(out.size / 22050 - 4.0) < 0.01


def test_load_missing_and_garbage(tmp_path):
    with pytest.raises(audio.AudioValidationError):
        audio.load_audio(tmp_path / "nope.wav")
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(audio.AudioValidationError):
        audio.load_audio(bad)


def test_analyze_clean_speech_is_good(speech, sr):
    rep = audio.analyze(speech, sr)
    assert rep.ok and rep.rating == "Good", rep.to_markdown()
    assert rep.snr_db > 30
    assert 6 < rep.speech_s <= 12


def test_analyze_rejects_silence_and_short(sr):
    assert not audio.analyze(np.zeros(sr * 5, dtype=np.float32), sr).ok
    assert not audio.analyze(synth_speech(2.0), sr).ok


def test_analyze_warns_short_noisy_clipped(sr):
    short = audio.analyze(synth_speech(4.0), sr)
    assert short.ok and any("10–30 s" in w for w in short.warnings)

    rng = np.random.default_rng(1)
    noisy = mix_at_snr(synth_speech(12.0), rng.standard_normal(12 * sr), 5)
    assert any("noise" in w.lower() for w in audio.analyze(noisy, sr).warnings)

    clipped = np.clip(synth_speech(12.0) * 10, -1, 1)
    assert any("clipping" in w for w in audio.analyze(clipped, sr).warnings)


def test_snr_estimate_is_monotonic(sr):
    clean = synth_speech(10.0)
    noise = np.random.default_rng(0).standard_normal(clean.size)
    est = [audio.estimate_snr_db(mix_at_snr(clean, noise, s), sr) for s in (30, 20, 10, 5, 0)]
    assert all(a > b for a, b in zip(est, est[1:])), est


def test_preprocess_normalises_trims_caps(sr):
    y = np.concatenate([np.zeros(sr), 0.01 * synth_speech(40.0), np.zeros(sr)]).astype(np.float32)
    out = audio.preprocess(y, sr)
    rms_db = 20 * np.log10(np.sqrt(np.mean(out**2)))
    assert abs(rms_db - (-20)) < 1.5
    assert np.max(np.abs(out)) <= 0.951
    assert out.size <= 30 * sr
    assert np.abs(out[: int(0.05 * sr)]).max() > 1e-3  # leading silence removed


def test_preprocess_denoise_reduces_noise(sr):
    clean = synth_speech(10.0)
    noisy = mix_at_snr(clean, np.random.default_rng(0).standard_normal(clean.size), 5)
    before = audio.estimate_snr_db(noisy, sr)
    after = audio.estimate_snr_db(audio.denoise(noisy, sr), sr)
    assert after > before + 3


def test_prepare_reference_roundtrip(tmp_path, sr):
    p = audio.save_wav(tmp_path / "ref.wav", synth_speech(10.0), sr)
    y, rep = audio.prepare_reference(p)
    assert rep.ok and y.dtype == np.float32
    silent = audio.save_wav(tmp_path / "silent.wav", np.zeros(sr * 5), sr)
    with pytest.raises(audio.AudioValidationError):
        audio.prepare_reference(silent)
