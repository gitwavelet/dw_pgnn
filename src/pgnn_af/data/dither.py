"""주기적 random-phase multisine dither (계획서 3.4절)."""
from __future__ import annotations

import numpy as np


def multisine(period: int, fs: float, f_lo: float, f_hi: float, rms: float, rng) -> np.ndarray:
    freqs = np.fft.rfftfreq(int(period), 1.0 / fs)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    X = np.zeros(len(freqs), complex)
    X[band] = np.exp(1j * rng.uniform(0, 2 * np.pi, int(band.sum())))
    x = np.fft.irfft(X, int(period))
    return x * (rms / max(x.std(), 1e-12))


def tiled(x: np.ndarray, N: int) -> np.ndarray:
    return np.resize(np.asarray(x, float), int(N))
