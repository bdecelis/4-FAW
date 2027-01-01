"""Source separation through audio.cpp (Milestone 1c).

Milestone 1b took the vocal stem out of Flash's song with ACE-Step's extract task, which
regenerates the vocal and let synth parts bleed in. A separation model instead splits
the actual recording, so what comes out is the sung vocal itself.

audio.cpp (https://github.com/0xShug0/audio.cpp, Apache 2.0) runs separation models in
C++ on CUDA, Vulkan, Metal or the CPU, with no Python. 4-FAW calls its command-line
program, so nothing is linked in and nothing is installed by 4-FAW:

    audiocpp_cli --task sep --family mel_band_roformer --model <model> \\
        --backend best --audio song_44k.wav --out-dir stems

The models used here, as audio.cpp's model licence table lists them (checked
18 Dec 2026): Mel-Band RoFormer (vocals; MIT) and HTDemucs (drums, bass, other and
vocals, or six stems with guitar and piano; MIT).
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from . import audio as au

SEP_RATE = 44100  # the separation models are trained on 44.1 kHz audio

MODEL_IDS = {"mel_band_roformer": "mel-band-roformer", "htdemucs": "htdemucs", "htdemucs_6stems": "htdemucs", "bs_roformer": "bs-roformer"}
# FAW_VOCAL_SEPARATOR_FAMILY or FAW_STEM_SEPARATOR_FAMILY set to stem_fission uses Stem Fission
# (faw/stemfission.py) with FAW_STEMFISSION_MODEL, instead of audio.cpp.


class Separator(Protocol):
    name: str
    model_id: str

    def separate(self, x: np.ndarray, sr: int) -> dict[str, np.ndarray]: ...

    def check(self) -> dict[str, Any]: ...


class SeparatorError(RuntimeError):
    pass


class AudioCppSeparator:
    """Runs one audio.cpp separation model through audiocpp_cli."""

    def __init__(self, cli: str, model: str, family: str = "mel_band_roformer", *, backend: str = "best", extra_args: str = "", timeout_s: float = 1800, cpu_fallback: bool = True):
        self.cli = cli
        self.model = model
        self.family = family
        self.backend = backend
        self.extra_args = extra_args
        self.timeout_s = timeout_s
        self.cpu_fallback = cpu_fallback
        self.last_backend = backend
        self.last_note = ""
        self.name = f"audio.cpp {family}"
        self.model_id = MODEL_IDS.get(family, family)

    def command(self, audio: Path, out_dir: Path, backend: str | None = None) -> list[str]:
        cmd = [self.cli, "--task", "sep"]
        # A GGUF file names its own family; a model folder needs --family.
        if not self.model.lower().endswith(".gguf"):
            cmd += ["--family", self.family]
        cmd += ["--model", self.model, "--backend", backend or self.backend, "--audio", str(audio), "--out-dir", str(out_dir)]
        return cmd + shlex.split(self.extra_args)

    def _run(self, cmd: list[str]) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s)
        except FileNotFoundError as e:
            raise SeparatorError(f"Can't run audio.cpp ({self.cli}): {e}") from e
        except subprocess.TimeoutExpired as e:
            raise SeparatorError(
                f"audio.cpp took longer than {self.timeout_s:.0f} s and was stopped. If it ran on the processor,"
                " check that FAW_AUDIOCPP_CLI is a CUDA or Vulkan build and FAW_AUDIOCPP_BACKEND is best, cuda or vulkan."
            ) from e

    def check(self) -> dict[str, Any]:
        cli = shutil.which(self.cli) or (self.cli if Path(self.cli).is_file() else None)
        model_ok = Path(self.model).exists()
        out: dict[str, Any] = {"ok": bool(cli and model_ok), "engine": "audio.cpp", "family": self.family, "cli": cli or self.cli, "model": self.model, "backend": self.backend}
        if not cli:
            out["error"] = f"Can't find audio.cpp's program {self.cli!r}. Set FAW_AUDIOCPP_CLI to the path of audiocpp_cli."
        elif not model_ok:
            out["error"] = f"Can't find the separation model at {self.model!r}."
        return out

    def separate(self, x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        n = len(x)
        with tempfile.TemporaryDirectory(prefix="faw-sep-") as d:
            src = Path(d) / "mix_44k.wav"
            out_dir = Path(d) / "stems"
            out_dir.mkdir()
            au.write_wav(src, au.resample(au.to_stereo(x), sr, SEP_RATE), SEP_RATE)
            t0 = time.monotonic()
            self.last_backend, self.last_note = self.backend, ""
            proc = self._run(self.command(src, out_dir))
            if proc.returncode != 0 and self.cpu_fallback and self.backend.strip().lower() != "cpu":
                # The graphics card failed (out of memory, a driver crash): once more on the
                # processor, slower but usually fine, as ACE Music 0.4.4 does.
                first = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["no message"]
                for p in out_dir.iterdir():
                    if p.is_file():
                        p.unlink()
                proc = self._run(self.command(src, out_dir, "cpu"))
                self.last_backend = "cpu"
                self.last_note = f"audio.cpp failed on the graphics card ({first[0][:200]}), so it ran on the processor."
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
                raise SeparatorError("audio.cpp separation failed:\n" + "\n".join(tail))
            stems = {p.stem.lower(): au.fit_length(au.read_audio(p, sr), n) for p in sorted(out_dir.rglob("*.wav"))}
            self.last_seconds = round(time.monotonic() - t0, 1)
        if not stems:
            raise SeparatorError("audio.cpp ran but wrote no stems")
        return stems


class MockSeparator:
    """For tests and mock mode: splits by frequency (200 Hz to 4 kHz is 'vocals').
    The two outputs add back up to the input, as a real vocal and instrumental would."""

    name = "mock separator"
    model_id = "mock"

    def check(self) -> dict[str, Any]:
        return {"ok": True, "engine": "mock"}

    def separate(self, x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        x = au.to_stereo(x)
        spec = np.fft.rfft(x, axis=0)
        f = np.fft.rfftfreq(len(x), 1 / sr)
        mask = ((f >= 200) & (f <= 4000)).astype(np.float32)[:, None]
        vocals = np.fft.irfft(spec * mask, n=len(x), axis=0).astype(np.float32)
        return {"vocals": vocals, "instrumental": (x - vocals).astype(np.float32)}


def vocal_split(stems: dict[str, np.ndarray], mix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(vocals, instrumental) from a separator's named outputs; the instrumental is the
    mix minus the vocals when the model gives no instrumental of its own."""
    vk = next((k for k in stems if "vocal" in k and "no_vocal" not in k and "instrum" not in k), None)
    if vk is None:
        raise SeparatorError(f"The separator gave no vocal stem (got {', '.join(stems) or 'nothing'})")
    vocals = stems[vk]
    ik = next((k for k in stems if any(w in k for w in ("instrum", "accomp", "no_vocal", "karaoke"))), None)
    inst = stems[ik] if ik else au.fit_length(mix, len(vocals)) - vocals
    return vocals, inst.astype(np.float32)


# Which separated stem stands in for which planned track (HTDemucs names).
DEMUCS_FOR_TRACK = {"drums": "drums", "percussion": "drums", "bass": "bass", "guitar": "guitar", "keyboard": "piano"}

# DeFormer's twelve stems: which ones make up each planned track (summed when several).
DEFORMER_FOR_TRACK = {
    "drums": ["drums"],
    "percussion": ["drums", "pitched_perc"],
    "bass": ["bass"],
    "guitar": ["e_guitar", "ac_guitar"],
    "keyboard": ["piano"],
    "synth": ["keys"],
    "strings": ["strings"],
    "brass": ["wind"],
    "woodwinds": ["wind"],
    "fx": ["sfx"],
}


def stems_for_track(stems: dict[str, np.ndarray], track: str) -> list[str]:
    """The separated stems that stand in for a planned track (several are summed)."""
    if track in ("vocals", "backing_vocals"):
        k = next((k for k in stems if "vocal" in k), None)
        return [k] if k else []
    if "e_guitar" in stems or "pitched_perc" in stems:  # DeFormer's names
        return [k for k in DEFORMER_FOR_TRACK.get(track, []) if k in stems]
    want = DEMUCS_FOR_TRACK.get(track)
    if want and want in stems:
        return [want]
    return ["other"] if "other" in stems else []


def stem_for_track(stems: dict[str, np.ndarray], track: str) -> str | None:
    keys = stems_for_track(stems, track)
    return keys[0] if keys else None


def get_separators(settings: Any) -> dict[str, Any]:
    """{'vocals': separator or None, 'stems': separator or None, 'why': {...}} from settings.
    Mock mode uses the mock vocal separator unless audio.cpp is set up."""
    cli = settings.audiocpp_cli or "audiocpp_cli"
    out: dict[str, Any] = {"vocals": None, "stems": None, "why": {}}
    for role, model, family in (
        ("vocals", settings.vocal_separator_model, settings.vocal_separator_family),
        ("stems", settings.stem_separator_model, settings.stem_separator_family),
    ):
        if family.strip().lower().replace("-", "_") == "stem_fission":
            from .stemfission import StemFissionSeparator

            sfsep = StemFissionSeparator.from_settings(settings, stems=("vocals",) if role == "vocals" else None)
            chk = sfsep.check()
            if chk["ok"]:
                out[role] = sfsep
            else:
                out["why"][role] = chk.get("error", "not ready")
            continue
        if role == "stems" and family.strip().lower() == "deformer":
            from .deformer import DeformerSeparator

            dsep = DeformerSeparator.from_settings(settings)
            chk = dsep.check()
            if chk["ok"]:
                out[role] = dsep
            else:
                out["why"][role] = chk.get("error", "not ready")
            continue
        if not model:
            out["why"][role] = "no model set"
            continue
        sep = AudioCppSeparator(cli, model, family, backend=settings.audiocpp_backend, extra_args=settings.audiocpp_args, cpu_fallback=getattr(settings, "audiocpp_cpu_fallback", True))
        chk = sep.check()
        if chk["ok"]:
            out[role] = sep
        else:
            out["why"][role] = chk.get("error", "not ready")
    if out["vocals"] is None and settings.backend == "mock":
        out["vocals"] = MockSeparator()
        out["why"]["vocals"] = "mock mode"
    return out
