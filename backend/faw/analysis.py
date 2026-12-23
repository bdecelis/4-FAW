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


# -- Milestone 1b: key and score checks -----------------------------------------------------
#
# These compare a stem with the score it was meant to follow. Pitch is read from a
# chromagram (energy per pitch class over time), which is rough but needs no model.

CHROMA_SR = 6000  # pitch content up to 2.5 kHz is enough for key and notes
CHROMA_FFT = 4096  # 0.68 s window, 1.5 Hz bins: separates semitones down to about 50 Hz
CHROMA_HOP = 256
# Krumhansl-Kessler key profiles.
_KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_PC_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _downsample(m: np.ndarray, sr: int, sr_out: int) -> np.ndarray:
    """Band-limited resample by cutting the spectrum (no aliasing)."""
    if sr <= sr_out:
        return m
    n_out = int(len(m) * sr_out / sr)
    spec = np.fft.rfft(m)[: n_out // 2 + 1]
    return (np.fft.irfft(spec, n_out) * (n_out / len(m))).astype(np.float32)


def chroma(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Pitch-class energy per frame, shape (frames, 12), and frames per second.

    Only spectral peaks count, so the spread of each partial over nearby bins doesn't
    leak into the neighbouring semitones (which matters for bass notes)."""
    m = _downsample(_mono(x), sr, CHROMA_SR)
    fs = float(min(sr, CHROMA_SR))
    if len(m) < CHROMA_FFT:
        m = np.pad(m, (0, CHROMA_FFT - len(m)))
    frames = 1 + (len(m) - CHROMA_FFT) // CHROMA_HOP
    freqs = np.fft.rfftfreq(CHROMA_FFT, 1 / fs)
    sel = (freqs >= 50) & (freqs <= 2500)
    pcs = (np.round(12 * np.log2(freqs[sel] / 440.0) + 69).astype(int)) % 12
    onehot = np.zeros((int(sel.sum()), 12), dtype=np.float32)
    onehot[np.arange(len(pcs)), pcs] = 1.0
    win = np.hanning(CHROMA_FFT).astype(np.float32)
    out = np.zeros((frames, 12), dtype=np.float32)
    step = 256  # frames per block, to keep memory low on long songs
    for f0 in range(0, frames, step):
        f1 = min(frames, f0 + step)
        idx = np.arange(CHROMA_FFT)[None, :] + CHROMA_HOP * np.arange(f0, f1)[:, None]
        mag = np.abs(np.fft.rfft(m[idx] * win, axis=1)).astype(np.float32)
        peak = np.zeros_like(mag)
        core = mag[:, 1:-1]
        is_peak = (core >= mag[:, :-2]) & (core > mag[:, 2:])
        peak[:, 1:-1] = np.where(is_peak, core, 0.0)
        out[f0:f1] = peak[:, sel] @ onehot
    return out, fs / CHROMA_HOP


def key_fit(x: np.ndarray, sr: int, scale_pcs: set[int] | tuple[int, ...]) -> float | None:
    """Share of pitched energy inside the key's scale, 0 to 1. Random notes give about 0.58."""
    c, _ = chroma(x, sr)
    total = c.sum(axis=0)
    if total.sum() <= 0:
        return None
    return round(float(total[list(scale_pcs)].sum() / total.sum()), 3)


def key_rank(x: np.ndarray, sr: int, scale_pcs: set[int] | tuple[int, ...]) -> int | None:
    """Where the key's scale ranks, 1 to 12, among all 12 transpositions of that scale by
    how much of the stem's pitched energy each holds. 1 means no other key of the same
    kind fits better. Overtones affect every transposition alike, so this is fairer to a
    single bass line or power chords than the key fit alone."""
    c, _ = chroma(x, sr)
    total = c.sum(axis=0)
    if total.sum() <= 0:
        return None
    pcs = np.array(sorted(scale_pcs))
    fits = [float(total[(pcs + t) % 12].sum()) for t in range(12)]
    return 1 + sum(1 for f in fits[1:] if f > fits[0] * (1 + 1e-6))


def key_estimate(x: np.ndarray, sr: int) -> str | None:
    c, _ = chroma(x, sr)
    prof = c.sum(axis=0)
    if prof.sum() <= 0:
        return None
    best, name = -2.0, None
    for root in range(12):
        for minor, kk in ((False, _KK_MAJOR), (True, _KK_MINOR)):
            r = float(np.corrcoef(prof, np.roll(kk, root))[0, 1])
            if r > best:
                best, name = r, f"{_PC_NAMES[root]} {'minor' if minor else 'major'}"
    return name


def _roll(notes: list[tuple[float, float, int]], frames: int, fps: float) -> np.ndarray:
    """Expected pitch classes per frame from (start_s, end_s, midi) notes."""
    r = np.zeros((frames, 12), dtype=np.float32)
    for s, e, p in notes:
        a, b = int(s * fps), max(int(s * fps) + 1, int(e * fps))
        r[a:min(b, frames), p % 12] = 1.0
    return r


def score_adherence(x: np.ndarray, sr: int, notes: list[tuple[float, float, int]]) -> dict[str, Any]:
    """How well a pitched stem follows its part. Compares the stem's chromagram with the
    part's notes, frame by frame (cosine similarity), against the same notes moved a
    tritone away. 'margin' above 0 means the stem follows the written notes."""
    if not notes:
        return {"chroma_match": None, "chroma_match_tritone": None, "margin": None}
    c, fps = chroma(x, sr)
    roll = _roll(notes, len(c), fps)
    active = roll.sum(axis=1) > 0
    loud = c.sum(axis=1) > 1e-3 * (c.sum(axis=1).max() + 1e-12)
    use = active & loud
    if not use.any():
        return {"chroma_match": None, "chroma_match_tritone": None, "margin": None}
    cn = c[use] / (np.linalg.norm(c[use], axis=1, keepdims=True) + 1e-12)

    def match(r: np.ndarray) -> float:
        rn = r[use] / (np.linalg.norm(r[use], axis=1, keepdims=True) + 1e-12)
        return float(np.mean(np.sum(cn * rn, axis=1)))

    m, t = match(roll), match(np.roll(roll, 6, axis=1))
    return {"chroma_match": round(m, 3), "chroma_match_tritone": round(t, 3), "margin": round(m - t, 3)}


def onset_f1(x: np.ndarray, sr: int, times: list[float], tol_s: float = 0.05) -> float | None:
    """F1 between the stem's onsets and the score's note starts (for drums)."""
    ref = np.unique(np.round(np.array(times), 3))
    est = onsets(x, sr)
    if len(ref) == 0 or len(est) == 0:
        return None
    hits = 0
    used = np.zeros(len(est), dtype=bool)
    for t in ref:
        d = np.abs(est - t)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol_s:
            used[j] = True
            hits += 1
    p, r = hits / len(est), hits / len(ref)
    return round(2 * p * r / (p + r), 3) if hits else 0.0


def band_bleed(x: np.ndarray, guide: np.ndarray, sr: int, floor_db: float = 30.0) -> float | None:
    """Share of the stem's energy in bands where its guide is nearly silent (more than
    floor_db below the guide's loudest band). High values suggest added instruments."""
    eg = (10 ** band_energies(guide, sr)).mean(axis=0)
    ex = (10 ** band_energies(x, sr)).mean(axis=0)
    if eg.max() <= 0 or ex.sum() <= 0:
        return None
    empty = eg < eg.max() * 10 ** (-floor_db / 10)
    return round(float(ex[empty].sum() / ex.sum()), 3)


def basic_pitch_f1(x: np.ndarray, sr: int, notes: list[tuple[float, float, int]], tol_s: float = 0.05) -> float | None:
    """Note F1 (onset within tol_s, same pitch class) using Spotify's Basic Pitch, if it
    is installed (pip install basic-pitch). Returns None when it isn't."""
    try:
        from basic_pitch.inference import predict  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None
    import tempfile
    from pathlib import Path

    if not notes:
        return None
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "stem.wav"
        au.write_wav(path, x, sr)
        try:
            _, _, events = predict(str(path))
        except Exception:  # noqa: BLE001
            return None
    est = [(float(e[0]), int(e[2])) for e in events]
    if not est:
        return 0.0
    used = [False] * len(est)
    hits = 0
    for s, _, p in notes:
        for j, (t, q) in enumerate(est):
            if not used[j] and abs(t - s) <= tol_s and q % 12 == p % 12:
                used[j] = True
                hits += 1
                break
    prec, rec = hits / len(est), hits / len(notes)
    return round(2 * prec * rec / (prec + rec), 3) if hits else 0.0


# -- Chord check: the chord heard in each bar against the score's chord -------------------
#
# Each bar's chromagram is matched against the 24 major and minor triads (cosine
# similarity), with a small bonus for triads that sit in the song's key so that unclear
# bars lean towards the key, and bars with little pitched energy count as no chord. The
# method is the usual chord-template one, as in Google Creative Lab's GemJam skills
# (Apache 2.0); this is our own code. It needs no model, so it is rough: a lone bass line
# reads as a triad on its note, which is why the root match is reported beside the chord.

_TRIADS = [(root, q, frozenset((root + i) % 12 for i in iv)) for root in range(12) for q, iv in (("maj", (0, 4, 7)), ("min", (0, 3, 7)))]
KEY_PRIOR = 0.08


def chord_label(chord: tuple[int, str] | None) -> str:
    if chord is None:
        return "N.C."
    return _PC_NAMES[chord[0]] + ("m" if chord[1] == "min" else "")


def match_chord(vec: np.ndarray, key_pcs: set[int] | tuple[int, ...] | None = None, prior: float = KEY_PRIOR) -> tuple[int, str] | None:
    """The major or minor triad that best fits a 12-bin pitch-class vector."""
    v = np.asarray(vec, dtype=np.float64)
    norm = float(np.sqrt((v * v).sum()))
    if norm <= 0:
        return None
    v = v / norm
    inkey = set(key_pcs or ())
    best, best_score = None, -np.inf
    for root, q, pcs in _TRIADS:
        score = float(sum(v[p] for p in pcs)) / np.sqrt(3) + (prior if inkey and pcs <= inkey else 0.0)
        if score > best_score:
            best, best_score = (root, q), score
    return best


def heard_chords(x: np.ndarray, sr: int, grid: Grid, key_pcs: set[int] | tuple[int, ...] | None = None, *, min_rel_energy: float = 0.1) -> list[tuple[int, str] | None]:
    """The chord heard in each bar of the grid (None where the bar is nearly silent)."""
    c, fps = chroma(x, sr)
    if len(c) == 0:
        return [None] * grid.bars
    centres = (np.arange(len(c)) * CHROMA_HOP + CHROMA_FFT / 2) / (CHROMA_SR if sr > CHROMA_SR else sr)
    spb = grid.seconds_per_bar
    vecs = []
    for b in range(grid.bars):
        sel = (centres >= b * spb) & (centres < (b + 1) * spb)
        vecs.append(c[sel].sum(axis=0) if sel.any() else np.zeros(12, np.float32))
    energy = np.array([float(v.sum()) for v in vecs])
    floor = min_rel_energy * float(np.median(energy[energy > 0])) if (energy > 0).any() else np.inf
    return [match_chord(v, key_pcs) if e > 0 and e >= floor else None for v, e in zip(vecs, energy)]


def _written(symbol: str) -> tuple[int, str | None, set[int]] | None:
    """(root, 'maj'/'min' or None for power and suspended chords, pitch classes)."""
    from .score import parse_chord

    try:
        root, iv = parse_chord(symbol)
    except ValueError:
        return None
    q = "min" if 3 in iv and 4 not in iv else "maj" if 4 in iv else None
    return root, q, {(root + i) % 12 for i in iv}


def chord_check(x: np.ndarray, sr: int, grid: Grid, chords: list[str], key_pcs: set[int] | tuple[int, ...] | None = None) -> dict[str, Any]:
    """How often the chord heard in each bar is the score's chord for that bar.

    - chord_match: same root, and same major or minor where the score's chord has a third
      (a power chord such as C5 matches on its root).
    - root_match: same root, whatever the quality.
    - fits: the heard triad shares at least two notes with the written chord.
    Bars with no written chord or nothing heard are left out of the shares."""
    heard = heard_chords(x, sr, grid, key_pcs)
    per_bar, n, chord_ok, root_ok, fits = [], 0, 0, 0, 0
    for b, h in enumerate(heard):
        w = _written(chords[b]) if b < len(chords) else None
        per_bar.append({"bar": b + 1, "written": chords[b] if b < len(chords) else None, "heard": chord_label(h)})
        if w is None or h is None:
            continue
        n += 1
        root, q, pcs = w
        hpcs = next(p for r, hq, p in _TRIADS if r == h[0] and hq == h[1])
        root_ok += h[0] == root
        chord_ok += h[0] == root and (q is None or q == h[1])
        fits += len(hpcs & pcs) >= 2
    share = (lambda k: round(k / n, 3) if n else None)
    return {"bars": len(heard), "bars_compared": n, "chord_match": share(chord_ok), "root_match": share(root_ok), "fits": share(fits), "per_bar": per_bar}
