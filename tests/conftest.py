import numpy as np
import pytest

SR = 22050


def synth_speech(seconds: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Speech-like test signal: harmonic 'syllables' (voiced bursts) separated by short pauses."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 120 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voiced = sum(np.sin(k * phase) / k for k in range(1, 8))
    envelope = (np.sin(2 * np.pi * 2.5 * t) > -0.2).astype(float)  # ~70% voiced, ~30% pauses
    y = 0.3 * voiced * envelope + 0.0005 * rng.standard_normal(t.size)
    return y.astype(np.float32)


@pytest.fixture
def speech():
    return synth_speech(12.0)


@pytest.fixture
def sr():
    return SR
