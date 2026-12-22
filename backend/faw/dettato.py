"""dettato (experimental): transcribe renders back to MIDI and compare them with the score.

dettato (https://github.com/kobimusic/dettato, Apache-2.0 code and weights) turns a
recording into MIDI: notes on the 88 piano keys, grouped into instrument tracks, plus a
drum track. Milestone 1c uses it as a render check: each render (Flash's song, every
cleaned stem, and the plain guide renders as a baseline) is transcribed and compared
with the MIDI master, so the report says how closely the render followed the score.

What to keep in mind when reading the numbers (from dettato's README and model cards):
- It writes performance MIDI: note times follow the recording, not a beat grid.
- Its instrument names are rough, so the check pools every pitched track and compares
  pitches and times, not instrument names.
- Pitched notes cover the 88 piano keys; drums need audio recorded at 40 kHz or more
  (4-FAW's renders are 48 kHz).
- Its benchmark figures are the author's own.
- Its code and weights are Apache-2.0, but the grouper's and the drum model's training
  data include sets with non-commercial terms (MUSDB18, MUSDB18-HQ and IRMAS, per their
  model cards). 4-FAW only measures with it, and its MIDI never goes into the audio.
  The registry still keeps it to experimental projects, as asked.

Like Flash and DeFormer it gets an environment of its own (FAW_DETTATO_HOME/venv):

    faw dettato setup       # the environment, PyTorch and dettato 2.0.1
    faw dettato download    # the four model repos into FAW_DETTATO_HOME/weights
    faw dettato check
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .config import Settings
from .flash_setup import WINDOWS_TORCH, Step, _is_312, find_base_python, run_steps, show

DETTATO_VERSION = "2.0.1"
RUNNER = Path(__file__).resolve().parent / "dettato_runner.py"
MODEL_ID = "dettato"
TRAINING_NOTE = """\
dettato's code and weights are Apache-2.0: https://github.com/kobimusic/dettato
Its model cards list the training data. Some of it carries non-commercial terms: MUSDB18
and IRMAS (the grouper) and MUSDB18-HQ (the drum model's orchestral percussion model).
4-FAW uses dettato only to measure renders against the score; its MIDI never goes into
the audio. 4-FAW runs it in experimental projects only."""


class DettatoError(RuntimeError):
    pass


# -- setup --------------------------------------------------------------------------------------


def plan_setup(settings: Settings, *, base_python: list[str] | None, use_uv: bool, torch_index: str | None = None, cpu: bool = False, platform: str = sys.platform) -> list[Step]:
    venv = settings.dettato_home / "venv"
    py = str(settings.dettato_python_path())
    steps: list[Step] = []
    if use_uv:
        steps.append(Step("Create dettato's environment (Python 3.13, made by uv)", ["uv", "venv", "--seed", "--python", "3.13", str(venv)]))
    else:
        if not base_python:
            raise RuntimeError("No Python 3.12 or newer found. Install one (python.org, or `uv`) or pass --python.")
        steps.append(Step("Create dettato's environment", [*base_python, "-m", "venv", str(venv)]))
    pip = [py, "-m", "pip", "install", "--disable-pip-version-check"]
    steps.append(Step("Update pip", [*pip, "--upgrade", "pip"]))
    if cpu:
        steps.append(Step("Install PyTorch (CPU only, slow)", [*pip, "torch", "--index-url", torch_index or "https://download.pytorch.org/whl/cpu"]))
    elif platform == "win32":
        spec, index = WINDOWS_TORCH
        steps.append(Step("Install PyTorch with CUDA 13", [*pip, spec, "--index-url", torch_index or index]))
    elif torch_index:
        steps.append(Step("Install PyTorch", [*pip, "torch", "--index-url", torch_index]))
    else:
        steps.append(Step("Install PyTorch", [*pip, "torch"]))
    steps.append(Step(f"Install dettato {DETTATO_VERSION} (Apache-2.0)", [*pip, f"dettato=={DETTATO_VERSION}"]))
    return steps


def setup(settings: Settings, *, python: str | None = None, torch_index: str | None = None, cpu: bool = False, no_uv: bool = False, dry_run: bool = False) -> int:
    if settings.dettato_python:
        print(f"FAW_DETTATO_PYTHON is set ({settings.dettato_python}), so 4-FAW uses that environment. Install dettato into it with:")
        print(f"    {show([settings.dettato_python, '-m', 'pip', 'install', f'dettato=={DETTATO_VERSION}'])}")
        return 0
    use_uv = not no_uv and not python and shutil.which("uv") is not None
    base = None if use_uv else find_base_python(python)
    if not use_uv and base and not _is_312(base):
        print(f"{' '.join(base)} is older than Python 3.12.")
        return 2
    try:
        steps = plan_setup(settings, base_python=base, use_uv=use_uv, torch_index=torch_index, cpu=cpu)
    except RuntimeError as e:
        print(e)
        return 2
    print(f"Setting up dettato (experimental render check) in {settings.dettato_home}")
    code = run_steps(steps, dry_run=dry_run)
    if code == 0 and not dry_run:
        print("\nDone. Next: `faw dettato download`, then `faw dettato check`.")
    return code


def weights_dir(settings: Settings) -> Path:
    return settings.dettato_home / "weights"


def download(settings: Settings, *, dry_run: bool = False) -> int:
    print(TRAINING_NOTE)
    cmd = [str(settings.dettato_python_path()), "-I", str(RUNNER), "--download", "--weights", str(weights_dir(settings))]
    print(f"\nDownloading dettato's four models (28M parameters in all) into {weights_dir(settings)}")
    if dry_run:
        print("    " + show(cmd))
        return 0
    if not settings.dettato_python_path().is_file():
        print("dettato's environment isn't set up yet. Run `faw dettato setup` first.")
        return 2
    code = subprocess.run(cmd).returncode
    if code != 0:
        print("Download incomplete. Run the command again to continue.")
        return 1
    print("Done. Next: `faw dettato check`.")
    return 0


# -- running it ---------------------------------------------------------------------------------


def _last_json(text: str) -> dict[str, Any] | None:
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


class DettatoTranscriber:
    name = "dettato"
    model_id = MODEL_ID

    def __init__(self, python: Path, weights: Path | None = None, *, device: str = "cuda", runner: Path = RUNNER, timeout_s: float = 3600):
        self.python = Path(python)
        self.weights = Path(weights) if weights else None
        self.device = device
        self.runner = runner
        self.timeout_s = timeout_s

    @classmethod
    def from_settings(cls, settings: Settings) -> "DettatoTranscriber":
        return cls(settings.dettato_python_path(), weights_dir(settings), device=settings.dettato_device)

    def _args(self) -> list[str]:
        # Local weights when downloaded; otherwise dettato fetches them from the Hub itself.
        return ["--weights", str(self.weights)] if self.weights and self.weights.is_dir() else []

    def _run(self, args: list[str], timeout_s: float) -> dict[str, Any]:
        cmd = [str(self.python), "-I", str(self.runner), *args, *self._args()]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
        except FileNotFoundError as e:
            raise DettatoError(f"Can't run dettato's Python ({self.python}): {e}") from e
        except subprocess.TimeoutExpired as e:
            raise DettatoError(f"dettato took longer than {timeout_s:.0f} s and was stopped") from e
        res = _last_json(proc.stdout)
        if res is None:
            tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-8:])
            raise DettatoError(f"dettato ended (exit code {proc.returncode}) without a result:\n{tail}")
        if not res.get("ok") and "error" in res:
            raise DettatoError(f"dettato failed: {res['error']}")
        return res

    def check(self) -> dict[str, Any]:
        if not self.python.is_file():
            return {"ok": False, "engine": "dettato", "error": "dettato isn't set up. Run `faw dettato setup`, then `faw dettato download`."}
        try:
            res = self._run(["--check"], 300)
        except DettatoError as e:
            return {"ok": False, "engine": "dettato", "error": str(e)}
        res["engine"] = "dettato"
        if res.get("missing_weights"):
            res["error"] = f"Model folders missing: {', '.join(res['missing_weights'])}. Run `faw dettato download`."
        return res

    def transcribe(self, files: list[Path]) -> dict[str, dict[str, Any]]:
        """{file path: {"tracks": [...], "info": {...}}} for every file, in one run."""
        if not files:
            return {}
        res = self._run(["--device", self.device, *[str(f) for f in files]], self.timeout_s)
        got = res.get("files") or {}
        return {str(f): got.get(str(f), {"tracks": []}) for f in files}


# -- comparing a transcription with the score ------------------------------------------------------


def pitched_notes(tracks: list[dict[str, Any]]) -> list[tuple[float, int]]:
    """(onset s, pitch) of every pitched note, pooled over tracks (dettato's instrument
    names are rough, so they aren't used)."""
    return sorted((float(n[0]), int(n[2])) for t in tracks if not t.get("is_drum") for n in t.get("notes", []))


def drum_hits(tracks: list[dict[str, Any]]) -> list[float]:
    return sorted(float(n[0]) for t in tracks if t.get("is_drum") for n in t.get("notes", []))


def match(ref: list[tuple[float, int]], est: list[tuple[float, int]], *, tol_s: float = 0.05, pitch: str = "exact") -> dict[str, Any]:
    """Greedy one-to-one matching of notes by onset (within tol_s) and pitch ("exact",
    "class" for the same note name in any octave, or "any" for onsets only)."""
    used = [False] * len(est)
    est_t = np.array([t for t, _ in est]) if est else np.zeros(0)
    offsets: list[float] = []
    for t, p in ref:
        if not len(est_t):
            break
        lo, hi = np.searchsorted(est_t, t - tol_s), np.searchsorted(est_t, t + tol_s, side="right")
        best, best_d = -1, tol_s + 1
        for j in range(lo, hi):
            if used[j]:
                continue
            q = est[j][1]
            ok = pitch == "any" or (pitch == "exact" and q == p) or (pitch == "class" and q % 12 == p % 12)
            d = abs(est[j][0] - t)
            if ok and d < best_d:
                best, best_d = j, d
        if best >= 0:
            used[best] = True
            offsets.append((est[best][0] - t) * 1000)
    hits = len(offsets)
    prec = hits / len(est) if est else 0.0
    rec = hits / len(ref) if ref else 0.0
    f1 = 2 * prec * rec / (prec + rec) if hits else 0.0
    return {
        "written": len(ref),
        "heard": len(est),
        "matched": hits,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "median_offset_ms": round(float(np.median(offsets)), 1) if offsets else None,
    }


def compare(tracks: list[dict[str, Any]], ref_notes: list[tuple[float, float, int]], ref_drums: list[float], *, tol_s: float = 0.05) -> dict[str, Any]:
    """How closely one transcribed render follows its part(s) of the MIDI master."""
    out: dict[str, Any] = {}
    est = pitched_notes(tracks)
    ref = sorted((float(s), int(p)) for s, _, p in ref_notes)
    if ref:
        out["notes"] = match(ref, est, tol_s=tol_s, pitch="exact")
        out["notes_any_octave"] = match(ref, est, tol_s=tol_s, pitch="class")
    if ref_drums:
        out["drums"] = match([(t, 0) for t in sorted(ref_drums)], [(t, 0) for t in drum_hits(tracks)], tol_s=tol_s, pitch="any")
    out["tracks_heard"] = [t.get("name", "?") for t in tracks]
    return out
