"""Objective checks for Milestone 1 (numpy only).

These numbers are rough guides that point the ear at problems; the method choice is
still made by listening. They answer three questions per stem:

- Does it sit on the grid? Onsets compared with the 16th-note grid, plus a tempo estimate.
- Did it copy its context? Similarity between the stem and the mix it listened to,
  a rough proxy for bleed.
- Is it usable? Level, peak and how much of it is silent.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import audio as au
from .project_store import Grid

N_FFT = 2048
HOP = 512
N_BANDS = 24


def _mono(x: np.ndarray) -> np.ndarray:
    return au.to_stereo(x).mean(axis=1)


def _stft_mag(x: np.ndarray) -> np.ndarray:
    m = _mono(x)
    if len(m) < N_FFT:
        m = np.pad(m, (0, N_FFT - len(m)))
    frames = 1 + (len(m) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    win = np.hanning(N_FFT).astype(np.float32)
    return np.abs(np.fft.rfft(m[idx] * win, axis=1)).astype(np.float32)


def band_energies(x: np.ndarray, sr: int) -> np.ndarray:
    """Log energy in N_BANDS log-spaced bands per frame, shape (frames, bands)."""
    mag = _stft_mag(x)
    freqs = np.fft.rfftfreq(N_FFT, 1 / sr)
    edges = np.geomspace(40, sr / 2, N_BANDS + 1)
    out = np.stack([(mag[:, (freqs >= a) & (freqs < b)] ** 2).sum(axis=1) for a, b in zip(edges[:-1], edges[1:])], axis=1)
    return np.log10(out + 1e-10)


def onset_envelope(x: np.ndarray) -> np.ndarray:
    mag = np.log1p(_stft_mag(x))
    flux = np.maximum(0, np.diff(mag, axis=0)).sum(axis=1)
    return np.concatenate([[0.0], flux]).astype(np.float32)


def onsets(x: np.ndarray, sr: int) -> np.ndarray:
    """Onset times in seconds by peak-picking the spectral-flux envelope."""
    env = onset_envelope(x)
    if env.max() <= 0:
        return np.array([])
    thresh = env.mean() + 1.0 * env.std()
    w = 3
    peaks = [
        i
        for i in range(w, len(env) - w)
        if env[i] > thresh and env[i] == env[i - w : i + w + 1].max()
    ]
    # A frame starts N_FFT samples before its end; an onset shows up in the flux about
    # half a window plus half a hop after the frame start (calibrated on click trains).
    return (np.array(peaks) * HOP + N_FFT // 2 + HOP // 2) / sr


def tempo_estimate(x: np.ndarray, sr: int, lo: float = 60, hi: float = 200) -> float | None:
    env = onset_envelope(x)
    env = env - env.mean()
    if not np.any(env):
        return None
    ac = np.correlate(env, env, mode="full")[len(env) - 1 :]
    fps = sr / HOP
    lags = np.arange(len(ac))
    valid = (lags >= fps * 60 / hi) & (lags <= fps * 60 / lo)
    if not valid.any():
        return None
    lag = lags[valid][np.argmax(ac[valid])]
    return float(60 * fps / lag)


def tempo_matches(estimate: float | None, target: float, tol: float = 0.04) -> bool:
    """True if the estimate is the target tempo, or half or double it, within tol."""
    if estimate is None:
        return False
    return any(abs(estimate * k - target) / target <= tol for k in (0.5, 1, 2))


def grid_alignment(x: np.ndarray, grid: Grid) -> dict[str, Any]:
    on = onsets(x, grid.sample_rate)
    if len(on) == 0:
        return {"onsets": 0, "median_offset_ms": None, "pct_within_25ms": None}
    step = 60.0 / grid.bpm / 4  # 16th notes
    dev = np.abs(on - np.round(on / step) * step) * 1000
    # Frame resolution is HOP / sr (about 11 ms at 48 kHz); offsets below that are noise.
    return {
        "onsets": int(len(on)),
        "median_offset_ms": round(float(np.median(dev)), 1),
        "pct_within_25ms": round(float(np.mean(dev <= 25) * 100), 1),
    }


def similarity(a: np.ndarray, b: np.ndarray, sr: int) -> float:
    """Correlation of band-energy patterns over time between two signals, -1 to 1.
    High values between a new stem and its context suggest the stem copied the context."""
    ea, eb = band_energies(a, sr), band_energies(b, sr)
    n = min(len(ea), len(eb))
    if n == 0:
        return 0.0
    ea, eb = ea[:n].ravel(), eb[:n].ravel()
    ea, eb = ea - ea.mean(), eb - eb.mean()
    den = float(np.linalg.norm(ea) * np.linalg.norm(eb))
    return float(ea @ eb / den) if den > 0 else 0.0


def spectral_distance(a: np.ndarray, b: np.ndarray, sr: int) -> float:
    """Mean absolute difference of log band energies (0 means identical)."""
    ea, eb = band_energies(a, sr), band_energies(b, sr)
    n = min(len(ea), len(eb))
    return float(np.mean(np.abs(ea[:n] - eb[:n]))) if n else 0.0


def level(x: np.ndarray, sr: int) -> dict[str, Any]:
    x = au.to_stereo(x)
    frame = int(0.05 * sr)
    m = _mono(x)
    n = len(m) // frame
    if n == 0:
        return {"rms_db": -180.0, "peak_db": -180.0, "silent_pct": 100.0}
    rms = np.sqrt(np.mean(m[: n * frame].reshape(n, frame) ** 2, axis=1))
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return {
        "rms_db": round(au.rms_db(x), 1),
        "peak_db": round(20 * np.log10(max(peak, 1e-9)), 1),
        "silent_pct": round(float(np.mean(rms < 10 ** (-50 / 20)) * 100), 1),
    }


def stem_report(x: np.ndarray, grid: Grid, context: np.ndarray | None = None) -> dict[str, Any]:
    align = grid_alignment(x, grid)
    # Sustained parts (pads, held chords) have too few onsets for a tempo estimate.
    enough = align["onsets"] >= 2 * grid.bars
    est = tempo_estimate(x, grid.sample_rate) if enough else None
    rep: dict[str, Any] = {
        **level(x, grid.sample_rate),
        **align,
        "tempo_estimate": round(est, 1) if est else None,
        "tempo_ok": tempo_matches(est, grid.bpm) if enough else None,
    }
    if context is not None and np.any(context):
        rep["context_similarity"] = round(similarity(x, context, grid.sample_rate), 3)
    return rep
