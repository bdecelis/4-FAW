"""Loudness as heard, following ITU-R BS.1770 (integrated loudness in LUFS).

Used to switch between takes of a stem at matched loudness, and to level the pieces of a
comp. The K-weighting is applied in the frequency domain (one FFT per channel), so no
filter library is needed. The circular wrap of the filter tails is far below what the
gating can notice.

The idea of matching takes by loudness comes from Composer (MIT, newyorkcompute); this is
our own implementation of the published standard.
"""

from __future__ import annotations

import numpy as np

# K-weighting filters from BS.1770, for 48 kHz: a high shelf (head effect) then a high pass.
_SHELF_B = (1.53512485958697, -2.69169618940638, 1.19839281085285)
_SHELF_A = (1.0, -1.69065929318241, 0.73248077421585)
_HIGHPASS_B = (1.0, -2.0, 1.0)
_HIGHPASS_A = (1.0, -1.99004745483398, 0.99007225036621)
_DESIGN_SR = 48000

ABSOLUTE_GATE = -70.0
RELATIVE_GATE = -10.0
MAX_MATCH_DB = 12.0


def _biquad_response(b: tuple[float, ...], a: tuple[float, ...], w: np.ndarray) -> np.ndarray:
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    return (b[0] + b[1] * z1 + b[2] * z2) / (a[0] + a[1] * z1 + a[2] * z2)


def k_weighting_power(n: int, sr: int) -> np.ndarray:
    """|H(f)|^2 of the K-weighting at the rfft bins of an n-sample signal."""
    f = np.fft.rfftfreq(n, 1.0 / sr)
    # Above 24 kHz the 48 kHz design has nothing to say; hold the shelf's top value.
    f = np.minimum(f, _DESIGN_SR / 2)
    w = 2 * np.pi * f / _DESIGN_SR
    h = _biquad_response(_SHELF_B, _SHELF_A, w) * _biquad_response(_HIGHPASS_B, _HIGHPASS_A, w)
    return np.abs(h) ** 2


def _to_lufs(mean_square: np.ndarray | float) -> np.ndarray | float:
    return -0.691 + 10 * np.log10(np.maximum(mean_square, 1e-20))


def integrated_lufs(x: np.ndarray, sr: int) -> float | None:
    """Integrated loudness of (samples, channels) audio, or None when it is silent."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[0]
    if n == 0:
        return None
    step = max(1, int(round(sr * 0.1)))
    if n < 4 * step:
        # Shorter than one 400 ms block: measure what there is as one block.
        step = max(1, n // 4)
    power = k_weighting_power(n, sr)
    n_steps = int(np.ceil(n / step))
    energies = np.zeros(n_steps)
    for c in range(min(x.shape[1], 2)):
        y = np.fft.irfft(np.fft.rfft(x[:, c]) * np.sqrt(power), n)
        sq = np.zeros(n_steps * step)
        sq[:n] = y * y
        energies += sq.reshape(n_steps, step).sum(axis=1)
    # 400 ms blocks overlapping by 75 % = four 100 ms steps each.
    n_blocks = max(1, n_steps - 3)
    block_energy = np.array([energies[i : i + 4].sum() for i in range(n_blocks)])
    block_len = np.array([min(4 * step, n - i * step) for i in range(n_blocks)], dtype=np.float64)
    ms = block_energy / np.maximum(block_len, 1)
    loud = _to_lufs(ms)
    audible = ms[loud > ABSOLUTE_GATE]
    if audible.size == 0:
        return None
    gate = _to_lufs(audible.mean()) + RELATIVE_GATE
    kept = audible[_to_lufs(audible) > gate]
    if kept.size == 0:
        kept = audible
    return float(_to_lufs(kept.mean()))


def match_db(loudness: float | None, reference: float | None, limit: float = MAX_MATCH_DB) -> float:
    """Gain in dB that brings a take to the reference loudness, within +/- limit dB.
    Silent takes, or a silent reference, get 0 dB."""
    if loudness is None or reference is None:
        return 0.0
    return float(np.clip(reference - loudness, -limit, limit))


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20))
