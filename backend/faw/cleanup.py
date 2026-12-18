"""Stem clean-up from the MIDI master (Milestone 1c).

The MIDI master says when each part plays. Two clean-ups follow from that:

- Muting (a MIDI gate): a stem is turned down wherever its part is silent, with short
  fades so nothing clicks. This removes bleed in the gaps (a synth in the vocal stem
  between lines, a guitar in an empty bar). It does not touch bleed while the part
  plays; the separator has to deal with that.
- Timing lock: the stem's note starts are matched against its part's note starts and
  the stem is moved, section by section, by the shift that lines them up best (up to
  a limit, 80 ms by default). Sections are joined with short crossfades.

Both are measured before and after, so the report shows what they changed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import audio as au

N_FFT = 1024
HOP = 128


def spans(notes: list[tuple[float, float, int]], join_gap: float = 0.0) -> list[tuple[float, float]]:
    """Time spans where a part plays, merging spans closer than join_gap seconds."""
    out: list[list[float]] = []
    for s, e, _ in sorted(notes):
        if out and s - out[-1][1] <= join_gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def gate_envelope(n: int, sr: int, sp: list[tuple[float, float]], *, pre: float = 0.04, release: float = 0.15, fade: float = 0.02, floor_db: float = -40.0) -> np.ndarray:
    """Gain per sample: 1 inside the spans (opened `pre` early and held `release` late),
    the floor elsewhere, with linear fades of `fade` seconds."""
    floor = 10 ** (floor_db / 20)
    env = np.full(n, floor, dtype=np.float32)
    f = max(1, int(fade * sr))
    for a, b in sp:
        i = max(0, int((a - pre) * sr))
        j = min(n, int((b + release) * sr))
        if j <= i:
            continue
        env[i:j] = 1.0
        up = np.linspace(floor, 1.0, f, dtype=np.float32)
        k = max(0, i - f)
        env[k:i] = np.maximum(env[k:i], up[f - (i - k) :])
        k2 = min(n, j + f)
        env[j:k2] = np.maximum(env[j:k2], up[::-1][: k2 - j])
    return env


def midi_gate(x: np.ndarray, sr: int, notes: list[tuple[float, float, int]], *, join_gap: float = 0.3, **kw: Any) -> np.ndarray:
    x = au.to_stereo(x)
    if not notes:
        return x
    env = gate_envelope(len(x), sr, spans(notes, join_gap), **kw)
    return (x * env[:, None]).astype(np.float32)


def gap_leak_db(x: np.ndarray, sr: int, notes: list[tuple[float, float, int]], *, margin: float = 0.25) -> float | None:
    """How loud the stem is where its part is silent, relative to where it plays (dB).
    -40 means the gaps are 40 dB quieter; near 0 means sound fills the gaps (bleed)."""
    x = au.to_stereo(x)
    if not notes or len(x) == 0:
        return None
    play = np.zeros(len(x), dtype=bool)
    near = np.zeros(len(x), dtype=bool)
    for a, b in spans(notes, 0.3):
        play[max(0, int(a * sr)) : int(b * sr)] = True
        near[max(0, int((a - margin) * sr)) : int((b + margin) * sr)] = True
    gaps = ~near
    if gaps.sum() < sr * 0.5 or play.sum() == 0:
        return None
    p2 = (x**2).mean(axis=1)
    on, off = float(p2[play].mean()), float(p2[gaps].mean())
    if on <= 0:
        return None
    return round(10 * np.log10(max(off, 1e-12) / on), 1)


# -- timing ------------------------------------------------------------------------------------


def _flux(x: np.ndarray) -> np.ndarray:
    m = au.to_stereo(x).mean(axis=1)
    if len(m) < N_FFT:
        m = np.pad(m, (0, N_FFT - len(m)))
    frames = 1 + (len(m) - N_FFT) // HOP
    win = np.hanning(N_FFT).astype(np.float32)
    mags = []
    step = 4096  # frames per block, to keep memory small
    for f0 in range(0, frames, step):
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(f0, min(frames, f0 + step))[:, None]
        mags.append(np.log1p(np.abs(np.fft.rfft(m[idx] * win, axis=1))))
    mag = np.concatenate(mags)
    flux = np.maximum(0, np.diff(mag, axis=0)).sum(axis=1)
    return np.concatenate([[0.0], flux]).astype(np.float32)


def _frame_time(i: np.ndarray | int, sr: int) -> np.ndarray | float:
    # Same calibration as analysis.onsets: a flux peak lands half a window plus half a hop in.
    return (np.asarray(i) * HOP + N_FFT // 2 + HOP // 2) / sr


def estimate_lag(x: np.ndarray, sr: int, times: list[float], *, max_shift: float = 0.08, window: tuple[float, float] | None = None) -> tuple[float, float]:
    """(lag in seconds, confidence) that best lines the stem's onsets up with `times`.
    A positive lag means the stem plays late. Confidence is the peak's height over the
    average of the other shifts (1 means no preference)."""
    flux = _flux(x)
    fps = sr / HOP
    t = _frame_time(np.arange(len(flux)), sr)
    lo, hi = window if window else (0.0, t[-1] if len(t) else 0.0)
    sel = (t >= lo) & (t < hi)
    if sel.sum() < 8:
        return 0.0, 1.0
    f = flux - np.median(flux[sel])
    f = np.maximum(f, 0)
    f[~sel] = 0
    if not f.any():
        return 0.0, 1.0
    target = np.zeros_like(f)
    for tt in times:
        if lo <= tt < hi:
            k = int(round((tt * sr - N_FFT // 2 - HOP // 2) / HOP))
            if 0 <= k < len(target):
                target[k] = 1.0
    if not target.any():
        return 0.0, 1.0
    # Smooth the target a little (about 8 ms) so near misses still count.
    ker = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    target = np.convolve(target, ker, mode="same")
    m = int(round(max_shift * fps))
    scores = []
    for lag in range(-m, m + 1):
        if lag >= 0:
            scores.append(float(np.dot(f[lag:], target[: len(target) - lag])))
        else:
            scores.append(float(np.dot(f[:lag], target[-lag:])))
    scores_a = np.array(scores)
    best = int(np.argmax(scores_a))
    rest = np.delete(scores_a, best)
    conf = float(scores_a[best] / (rest.mean() + 1e-9)) if len(rest) else 1.0
    return (best - m) / fps, conf


def _shift(x: np.ndarray, samples: int) -> np.ndarray:
    """Move audio earlier by `samples` (later if negative), keeping its length."""
    if samples == 0:
        return x
    out = np.zeros_like(x)
    if samples > 0:
        out[: len(x) - samples] = x[samples:]
    else:
        out[-samples:] = x[: len(x) + samples]
    return out


def timing_lock(
    x: np.ndarray,
    sr: int,
    times: list[float],
    segments: list[tuple[float, float]] | None = None,
    *,
    max_shift: float = 0.08,
    min_conf: float = 1.15,
    min_shift: float = 0.006,
    xfade: float = 0.02,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Shift the stem so its onsets meet `times`: one shift for the whole stem, then a
    shift per segment (section) where that section clearly prefers another one. Shifts
    under min_shift (a couple of analysis frames) are left alone as measurement noise."""
    x = au.to_stereo(x)
    g_lag, g_conf = estimate_lag(x, sr, times, max_shift=max_shift)
    if g_conf < min_conf or abs(g_lag) < min_shift:
        g_lag = 0.0
    report: dict[str, Any] = {"lag_ms": round(g_lag * 1000, 1), "confidence": round(g_conf, 2), "segments_ms": []}
    if not segments:
        return _shift(x, int(round(g_lag * sr))), report
    lags = []
    for a, b in segments:
        lag, conf = estimate_lag(x, sr, times, max_shift=max_shift, window=(a, b))
        lags.append(lag if conf >= min_conf and abs(lag - g_lag) >= min_shift else g_lag)
    report["segments_ms"] = [round(v * 1000, 1) for v in lags]
    if len(set(lags)) == 1:
        return _shift(x, int(round(lags[0] * sr))), report
    out = np.zeros_like(x)
    f = max(1, int(xfade * sr))
    shifted = {lag: _shift(x, int(round(lag * sr))) for lag in set(lags)}
    n = len(x)
    bounds = [int(a * sr) for a, _ in segments] + [n]
    bounds[0] = 0
    for k, lag in enumerate(lags):
        a, b = max(0, bounds[k]), min(n, bounds[k + 1])
        out[a:b] = shifted[lag][a:b]
        if k > 0 and lags[k - 1] != lag:
            i0, i1 = max(0, a - f // 2), min(n, a + f // 2)
            w = np.linspace(0, 1, i1 - i0, dtype=np.float32)[:, None]
            out[i0:i1] = shifted[lags[k - 1]][i0:i1] * (1 - w) + shifted[lag][i0:i1] * w
    return out, report


def onset_offsets_ms(x: np.ndarray, sr: int, times: list[float], tol: float = 0.1) -> dict[str, Any]:
    """Median distance (ms) from each written note start to the nearest heard onset, and
    the share of note starts with an onset within 30 ms."""
    from .analysis import onsets

    on = onsets(x, sr)
    ref = np.unique(np.round(np.array(times), 3))
    if len(on) == 0 or len(ref) == 0:
        return {"median_ms": None, "pct_within_30ms": None}
    d = np.array([np.min(np.abs(on - t)) for t in ref])
    d = d[d <= tol]
    if len(d) == 0:
        return {"median_ms": None, "pct_within_30ms": 0.0}
    return {"median_ms": round(float(np.median(d)) * 1000, 1), "pct_within_30ms": round(float(np.mean(d <= 0.03) * len(d) / len(ref) * 100), 1)}
