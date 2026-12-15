"""A rule-based synthesiser that stands in for the music models.

It follows the grid (tempo, metre, key) and the track name, so the whole app, the job
queue and the Milestone 1 test runner can be exercised without a GPU. It is not a
music model; nothing it makes should be judged for quality.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from ..project_store import Grid
from .base import GenRequest, GenResult, Progress

NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def parse_key(key: str) -> tuple[int, bool]:
    """'F# minor' -> (6, True). Unknown keys fall back to C major."""
    key = key.strip().replace("♯", "#").replace("♭", "b")
    if not key or key[0].upper() not in NOTES:
        return 0, False
    root = NOTES[key[0].upper()]
    rest = key[1:].strip()
    if rest.startswith("#"):
        root += 1
    elif rest.startswith("b"):
        root -= 1
    return root % 12, "min" in key.lower()


def _midi_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


class MockModel:
    MODEL_ID = "mock-synth"

    def model_id_for(self, task: str) -> str:
        return self.MODEL_ID

    def check(self) -> dict[str, Any]:
        return {"ok": True, "detail": "Built-in test synthesiser (no GPU needed)"}

    def generate(self, req: GenRequest, progress: Progress | None = None) -> GenResult:
        seed = req.seed if req.seed is not None and req.seed >= 0 else _stable_seed(req.caption, req.track, req.task)
        rng = np.random.default_rng(seed)
        g = req.grid
        if progress:
            progress(0.1, f"mock {req.task}")
        if req.task == "text2music":
            parts = [self._role(r, g, rng, req.lyrics) for r in ("drums", "bass", "keyboard")]
            y = sum(parts) / 2.0
        elif req.task in ("lego", "extract"):
            y = self._role(req.track or "synth", g, rng, req.lyrics)
            if req.task == "extract":
                # A real extraction leaves faint traces of the other instruments behind.
                y = y + 0.03 * _fit(req.src_audio, g.length)
        elif req.task == "cover":
            src = _fit(req.src_audio, g.length)
            fresh = self._role(req.track or "synth", g, rng, req.lyrics) if req.track else src
            y = req.cover_strength * _lowpass(src) + (1 - req.cover_strength) * fresh
        elif req.task == "repaint":
            y = _fit(req.src_audio, g.length).copy()
            a, b = req.repaint_s or (0.0, g.duration_s)
            ia, ib = int(a * g.sample_rate), int(b * g.sample_rate)
            y[ia:ib] = self._role(req.track or "synth", g, rng)[ia:ib]
        else:  # complete
            y = _fit(req.src_audio, g.length) + self._role("keyboard", g, rng)
        y = np.clip(y, -1, 1).astype(np.float32)
        if progress:
            progress(1.0, "done")
        return GenResult(
            audio=y,
            seed=int(seed),
            model_id=self.MODEL_ID,
            settings={"task": req.task, "track": req.track, "instruction": req.instruction},
        )

    # -- synthesis -----------------------------------------------------------------
    def _role(self, role: str, g: Grid, rng: np.random.Generator, lyrics: str = "") -> np.ndarray:
        n = g.length
        sr = g.sample_rate
        beat = 60.0 / g.bpm
        root, minor = parse_key(g.key)
        third = 3 if minor else 4
        out = np.zeros(n, dtype=np.float32)
        t = np.arange(n) / sr
        beats = int(g.duration_s / beat)

        def place(sig: np.ndarray, at_s: float, gain: float = 1.0) -> None:
            i = int(round(at_s * sr))
            j = min(n, i + len(sig))
            if i < n:
                out[i:j] += gain * sig[: j - i]

        if role in ("drums", "percussion"):
            kick = _env(0.25, sr, 18) * np.sin(2 * np.pi * np.cumsum(np.linspace(120, 45, int(0.25 * sr))) / sr)
            snare = _env(0.18, sr, 25) * rng.standard_normal(int(0.18 * sr)) * 0.6
            hat = _env(0.05, sr, 80) * rng.standard_normal(int(0.05 * sr)) * 0.3
            for b in range(beats):
                pos = b % g.beats_per_bar
                if role == "drums":
                    if pos in (0, 2) or rng.random() < 0.08:
                        place(kick, b * beat, 0.9)
                    if pos in (1, 3):
                        place(snare, b * beat, 0.7)
                    place(hat, b * beat)
                    place(hat, b * beat + beat / 2, 0.6)
                else:
                    for k in range(4):
                        place(hat, b * beat + k * beat / 4, 0.5 if k % 2 else 0.8)
        elif role == "bass":
            pattern = [0, 0, 7, 5] if rng.random() < 0.5 else [0, 7, 0, 10 if minor else 11]
            note_len = beat
            for b in range(beats):
                m = 36 + root + pattern[b % len(pattern)]
                tt = np.arange(int(note_len * sr)) / sr
                sig = np.sin(2 * np.pi * _midi_hz(m) * tt) * _env(note_len, sr, 4)
                place(sig.astype(np.float32), b * beat, 0.5)
        elif role in ("vocals", "backing_vocals"):
            # A sung-like line whose melody depends on the lyrics, so the lyrics test can
            # tell "lyrics changed the output" from "lyrics were ignored".
            lrng = np.random.default_rng(_stable_seed(lyrics) if lyrics else int(rng.integers(1 << 30)))
            scale = [0, 2, third, 5, 7, 8 if minor else 9, 10 if minor else 11]
            for b in range(0, beats, 1):
                if b % 8 >= 6:
                    continue
                deg = scale[int(lrng.integers(len(scale)))]
                m = 60 + root + deg + (-12 if role == "backing_vocals" else 0)
                tt = np.arange(int(beat * sr)) / sr
                vib = 1 + 0.01 * np.sin(2 * np.pi * 5.5 * tt)
                sig = (np.sin(2 * np.pi * _midi_hz(m) * vib * tt) + 0.3 * np.sin(4 * np.pi * _midi_hz(m) * tt)) * _env(
                    beat, sr, 3
                )
                place(sig.astype(np.float32), b * beat, 0.3)
        elif role in ("keyboard", "strings", "synth", "brass", "woodwinds", "guitar"):
            prog = [0, 5, 7, 0] if not minor else [0, 8, 3, 10]
            bar = g.seconds_per_bar
            for bi in range(g.bars):
                r = 48 + root + prog[bi % len(prog)]
                chord = [r, r + third, r + 7]
                tt = np.arange(int(bar * sr)) / sr
                if role == "guitar":
                    for k in range(g.beats_per_bar * 2):
                        m = chord[k % 3] + 12
                        nt = np.arange(int(beat / 2 * sr)) / sr
                        sig = np.sign(np.sin(2 * np.pi * _midi_hz(m) * nt)) * _env(beat / 2, sr, 10) * 0.15
                        place(sig.astype(np.float32), bi * bar + k * beat / 2)
                else:
                    sig = sum(np.sin(2 * np.pi * _midi_hz(m + (12 if role == "synth" else 0)) * tt) for m in chord)
                    attack = np.minimum(1, tt / (0.4 if role == "strings" else 0.02))
                    place((sig * attack * 0.12).astype(np.float32), bi * bar)
        else:  # fx and anything else: filtered noise swell per section
            noise = rng.standard_normal(n).astype(np.float32)
            swell = 0.5 * (1 - np.cos(2 * np.pi * t / g.seconds_per_bar / 4))
            out += _lowpass(noise[:, None])[:, 0] * swell.astype(np.float32) * 0.2
        return np.repeat(out[:, None], 2, axis=1)


def _env(length_s: float, sr: int, decay: float) -> np.ndarray:
    tt = np.arange(int(length_s * sr)) / sr
    return np.exp(-decay * tt).astype(np.float32)


def _fit(x: np.ndarray | None, n: int) -> np.ndarray:
    from ..audio import fit_length

    return fit_length(x if x is not None else np.zeros((n, 2), np.float32), n)


def _lowpass(x: np.ndarray, width: int = 24) -> np.ndarray:
    """Moving-average low-pass (a short FIR), applied per channel."""
    k = np.ones(width, dtype=np.float32) / width
    return np.stack([np.convolve(x[:, c], k, mode="same") for c in range(x.shape[1])], axis=1).astype(np.float32)
