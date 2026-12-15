"""Guide renders: turn a part's notes into plain audio.

With FluidSynth and a General MIDI SoundFont (FAW_FLUIDSYNTH, FAW_SOUNDFONT), parts
are rendered with real instrument samples. Without them, a small built-in synthesiser
renders the same notes, so the tests still run anywhere. Either way the timing and
pitches are exact; the music model's cover task adds the real sound afterwards.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import audio as au
from .arrange import CRASH, HAT, KICK, OPEN_HAT, RIDE, SHAKER, SNARE, Part, write_midi
from .project_store import Grid


def fluidsynth_available(fluidsynth: str, soundfont: str) -> bool:
    return bool(soundfont) and Path(soundfont).is_file() and shutil.which(fluidsynth or "fluidsynth") is not None


def render_part(
    part: Part,
    grid: Grid,
    *,
    fluidsynth: str = "fluidsynth",
    soundfont: str = "",
    seed: int = 0,
) -> tuple[np.ndarray, str]:
    """Return (audio, renderer name)."""
    if fluidsynth_available(fluidsynth, soundfont):
        try:
            return _render_fluidsynth(part, grid, fluidsynth, soundfont), "fluidsynth"
        except (OSError, subprocess.SubprocessError, RuntimeError):
            pass
    return _render_builtin(part, grid, seed), "built-in synth"


def _render_fluidsynth(part: Part, grid: Grid, fluidsynth: str, soundfont: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        mid = Path(d) / "part.mid"
        wav = Path(d) / "part.wav"
        write_midi(mid, [part], grid.bpm, grid.beats_per_bar)
        cmd = [shutil.which(fluidsynth) or fluidsynth, "-ni", "-g", "0.6", "-r", str(grid.sample_rate), "-F", str(wav), soundfont, str(mid)]
        subprocess.run(cmd, check=True, capture_output=True, timeout=600)
        if not wav.exists():
            raise RuntimeError("FluidSynth wrote no audio")
        x = au.read_audio(wav, grid.sample_rate)
    return _normalise(au.fit_length(x, grid.length))


def _normalise(x: np.ndarray, target_db: float = -18.0) -> np.ndarray:
    r = au.rms_db(x)
    if r < -100:
        return x
    y = x * (10 ** ((target_db - r) / 20))
    peak = float(np.max(np.abs(y)))
    return (y * (0.98 / peak) if peak > 0.98 else y).astype(np.float32)


def _hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _render_builtin(part: Part, grid: Grid, seed: int) -> np.ndarray:
    sr = grid.sample_rate
    n = grid.length
    step_s = 60.0 / grid.bpm / 4
    out = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(seed)

    def place(sig: np.ndarray, at: int, gain: float) -> None:
        if at >= n:
            return
        j = min(n, at + len(sig))
        out[at:j] += gain * sig[: j - at]

    for note in part.notes:
        at = int(round(note.start * step_s * sr))
        length = max(1, int(note.dur * step_s * sr))
        g = note.vel / 127
        if part.is_drum:
            place(_drum(note.pitch, sr, rng), at, g)
            continue
        t = np.arange(length) / sr
        f = _hz(note.pitch)
        if part.track == "bass":
            sig = np.tanh(2.5 * (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t))) * np.exp(-2.5 * t)
        elif part.track == "guitar":
            raw = 2 * ((f * t) % 1.0) - 1  # saw
            sig = np.tanh(6 * raw) * 0.5 * np.exp(-1.5 * t)
        elif part.track in ("vocals", "backing_vocals"):
            vib = 1 + 0.006 * np.sin(2 * np.pi * 5.5 * t)
            ph = 2 * np.pi * f * np.cumsum(vib) / sr
            sig = (np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)) * np.minimum(1, t / 0.03)
        else:  # held chords and leads
            ph = 2 * np.pi * f * t
            sig = (np.sin(ph) + 0.3 * np.sin(2 * ph + 0.3) + 0.15 * np.sin(3 * ph)) * np.minimum(1, t / 0.08)
        rel = min(len(sig), int(0.01 * sr))
        if rel:
            sig[-rel:] *= np.linspace(1, 0, rel)
        place(sig.astype(np.float32), at, g * 0.4)
    return _normalise(np.repeat(out[:, None], 2, axis=1))


def _drum(pitch: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    def env(sec: float, decay: float) -> np.ndarray:
        return np.exp(-decay * np.arange(int(sec * sr)) / sr).astype(np.float32)

    if pitch == KICK:
        e = env(0.3, 14)
        f = np.linspace(110, 45, len(e))
        return (np.sin(2 * np.pi * np.cumsum(f) / sr) * e).astype(np.float32)
    if pitch == SNARE:
        e = env(0.2, 22)
        return (0.7 * rng.standard_normal(len(e)) * e + 0.3 * np.sin(2 * np.pi * 190 * np.arange(len(e)) / sr) * e).astype(np.float32)
    if pitch in (CRASH, RIDE):
        e = env(1.2 if pitch == CRASH else 0.4, 3 if pitch == CRASH else 8)
        noise = rng.standard_normal(len(e))
        return (0.3 * np.diff(noise, prepend=0) * e).astype(np.float32)
    if pitch in (HAT, OPEN_HAT, SHAKER):
        e = env(0.25 if pitch == OPEN_HAT else 0.05, 12 if pitch == OPEN_HAT else 70)
        noise = rng.standard_normal(len(e))
        return (0.25 * np.diff(noise, prepend=0) * e).astype(np.float32)
    e = env(0.1, 30)
    return (0.3 * rng.standard_normal(len(e)) * e).astype(np.float32)


def render_parts(parts: list[Part], grid: Grid, *, fluidsynth: str = "fluidsynth", soundfont: str = "", seed: int = 0) -> tuple[dict[str, np.ndarray], str]:
    audio: dict[str, np.ndarray] = {}
    used = set()
    for i, p in enumerate(parts):
        x, r = render_part(p, grid, fluidsynth=fluidsynth, soundfont=soundfont, seed=seed + i)
        audio[p.name] = x
        used.add(r)
    return audio, ", ".join(sorted(used)) or "none"
