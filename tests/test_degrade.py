import numpy as np
import pytest

from cloneme.eval.degrade import Condition, apply_condition, babble_noise, crop, mix_at_snr, power, telephone_band
from tests.conftest import synth_speech


@pytest.mark.parametrize("snr", [20, 10, 5, 0])
def test_mix_at_snr_exact(snr):
    clean = 0.05 * synth_speech(5.0)  # quiet enough that the anti-clipping rescale never triggers
    noise = np.random.default_rng(0).standard_normal(clean.size).astype(np.float32)
    mixed = mix_at_snr(clean, noise, snr)
    assert np.max(np.abs(mixed)) < 0.99
    measured = 10 * np.log10(power(clean) / power(mixed - clean))
    assert abs(measured - snr) < 0.5


def test_mix_tiles_short_noise():
    clean = synth_speech(3.0)
    assert mix_at_snr(clean, np.ones(100, dtype=np.float32), 10).size == clean.size


def test_crop():
    y = synth_speech(10.0)
    assert crop(y, 22050, 3).size == 3 * 22050
    with pytest.raises(ValueError):
        crop(y, 22050, 20)


def test_telephone_removes_high_band():
    sr = 22050
    t = np.arange(sr * 2) / sr
    tone_hi = np.sin(2 * np.pi * 6000 * t).astype(np.float32)
    tone_mid = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    assert power(telephone_band(tone_hi, sr)) < 0.01 * power(tone_hi)
    assert power(telephone_band(tone_mid, sr)) > 0.5 * power(tone_mid)


def test_babble_and_conditions_deterministic():
    others = [synth_speech(8.0, seed=i) for i in range(3)]
    assert babble_noise(1000, others, np.random.default_rng(42)).shape == (1000,)
    y = synth_speech(6.0)
    conds = [Condition("clean"), Condition("w", "white", 10), Condition("b", "babble", 10), Condition("t", telephone=True)]
    for c in conds:
        a = apply_condition(y, 22050, c, np.random.default_rng(42), others)
        b = apply_condition(y, 22050, c, np.random.default_rng(42), others)
        assert np.array_equal(a, b) and a.shape == y.shape
    assert np.array_equal(apply_condition(y, 22050, Condition("clean"), np.random.default_rng(0)), y)


def test_babble_requires_sources():
    with pytest.raises(ValueError):
        babble_noise(100, [], np.random.default_rng(0))
