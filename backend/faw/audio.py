"""Small audio helpers: reading, writing, mixing and hashing.

Audio is handled as float32 numpy arrays shaped (samples, channels), always stereo
inside the app.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import soundfile as sf


def to_stereo(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    return x


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Linear-interpolation resampler. Good enough for placing imported stems on the grid;
    a proper polyphase resampler can replace it later."""
    if sr_in == sr_out or len(x) == 0:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    t_in = np.arange(len(x)) / sr_in
    t_out = np.arange(n_out) / sr_out
    return np.stack([np.interp(t_out, t_in, x[:, c]) for c in range(x.shape[1])], axis=1).astype(np.float32)


def read_audio(source: str | Path | bytes, sr: int) -> np.ndarray:
    """Read any file soundfile understands (WAV, FLAC, OGG, and MP3 with libsndfile >= 1.1)."""
    if isinstance(source, (bytes, bytearray)):
        data, file_sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
    else:
        data, file_sr = sf.read(str(source), dtype="float32", always_2d=True)
    return resample(to_stereo(data), file_sr, sr)


def encode_wav(x: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, to_stereo(x), sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def write_wav(path: str | Path, x: np.ndarray, sr: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), to_stereo(x), sr, subtype="FLOAT")


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Pad with silence or trim so the audio is exactly n samples long."""
    x = to_stereo(x)
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros((n - len(x), x.shape[1]), dtype=np.float32)])


def mix(stems: list[np.ndarray], n: int, gains: list[float] | None = None) -> np.ndarray:
    """Sum stems to length n. Peak-normalises only if the sum would clip."""
    out = np.zeros((n, 2), dtype=np.float32)
    for i, s in enumerate(stems):
        g = 1.0 if gains is None else gains[i]
        out += g * fit_length(s, n)
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.99:
        out *= 0.99 / peak
    return out


def silence(n: int) -> np.ndarray:
    return np.zeros((n, 2), dtype=np.float32)


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def peaks(x: np.ndarray, buckets: int = 1000) -> list[float]:
    """Max absolute value per bucket, for drawing a waveform."""
    mono = np.max(np.abs(to_stereo(x)), axis=1)
    if len(mono) == 0:
        return []
    edges = np.linspace(0, len(mono), buckets + 1).astype(int)
    return [float(mono[a:b].max()) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])]


def rms_db(x: np.ndarray) -> float:
    x = to_stereo(x)
    r = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
    return 20 * np.log10(max(r, 1e-9))
