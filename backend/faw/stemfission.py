"""Stem Fission: Meta's four-stem separator (MIT), plus its vocal de-reverb model.

Stem Fission (https://github.com/facebookresearch/stem-fission) splits a song into
vocals, drums, bass and other. A third model takes the reverb off an isolated vocal.
Its code and weights are MIT (its LICENSE file and README, checked 30 Dec 2026); the
audio encoder's weights come from PupuM2D, also MIT. The training data isn't stated.

| Model             | Stems                        | VRAM (bf16) | Download |
|-------------------|------------------------------|-------------|----------|
| v1-Large          | vocals, drums, bass, other   | about 7 GB  | 4.1 GB   |
| v1-Small          | vocals, drums, bass, other   | about 4 GB  | 1.8 GB   |
| dereverb-v1-Large | vocals (dry), reverb         | about 7 GB  | 3.6 GB   |

It needs PyTorch 2.11 or newer, so like Flash and DeFormer it gets an environment of its
own (FAW_STEMFISSION_HOME/venv, by default data/stemfission/venv):

    faw stemfission setup                     # the environment and Stem Fission's code
    faw stemfission download                  # v1-Large; --model v1-Small or dereverb-v1-Large
    faw stemfission check

4-FAW runs Stem Fission's own command-line program in that environment for each song,
so the model loads, separates and exits, and the GPU is free again for Flash and ACE-Step:

    python -m stem_fission.cli song.wav --model v1-Large --output-dir out --weights-dir W
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from . import audio as au
from .config import Settings
from .flash_setup import WINDOWS_TORCH, Step, _is_312, find_base_python, run_steps, show
from .separate import SEP_RATE, SeparatorError

# Stem Fission's code at the commit checked on 30 Dec 2026 (version 1.0.0).
STEMFISSION_COMMIT = "68b464ecb92f6d6b60747e52a46279b77e401db5"
STEMFISSION_URL = f"https://github.com/facebookresearch/stem-fission/archive/{STEMFISSION_COMMIT}.zip"
HF_REPO = "facebook/stem-fission"

# The weight files of each model, as stem_fission/models.py names them at that commit.
WEIGHTS = {
    "v1-Large": (
        "stem-fission-v1-Large-encoder-8045edcd.pt",
        "stem-fission-v1-Large-vocals-9b7b98a7.pt",
        "stem-fission-v1-Large-drums-d6cba0a7.pt",
        "stem-fission-v1-Large-bass-ebeedc44.pt",
    ),
    "v1-Small": (
        "stem-fission-v1-Small-encoder-da2aaa09.pt",
        "stem-fission-v1-Small-separator-967e9642.pt",
    ),
    "dereverb-v1-Large": (
        "stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
        "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt",
    ),
}
STEMS = {"v1-Large": ("vocals", "drums", "bass", "other"), "v1-Small": ("vocals", "drums", "bass", "other"), "dereverb-v1-Large": ("vocals", "reverb")}
QUALITIES = ("medium", "high", "highest")

# Registry ids for the models.
MODEL_IDS = {"v1-Large": "stem-fission-v1-large", "v1-Small": "stem-fission-v1-small", "dereverb-v1-Large": "stem-fission-dereverb"}
MODEL_FOR_ID = {v: k for k, v in MODEL_IDS.items()}

LICENCE_NOTE = f"""\
Stem Fission's code and weights are under the MIT licence (its LICENSE file and README,
https://github.com/facebookresearch/stem-fission); the audio encoder's weights are derived
from PupuM2D, also MIT. The weights download from https://huggingface.co/{HF_REPO}
without an account. Its training data isn't stated, so check that before selling music
made with its stems. This is not legal advice."""

OOM_HINT = (
    "The GPU ran out of memory. v1-Large needs about 7 GB: pick Stem Fission v1-Small (about 4 GB), "
    "or stop what else is on the GPU (`faw stop` stops ACE-Step) and run the step again."
)


def python_path(settings: Settings) -> Path:
    venv = settings.stemfission_home / "venv"
    return venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"


def weights_dir(settings: Settings) -> Path:
    return settings.stemfission_home / "weights"


def missing_weights(settings: Settings, model: str) -> list[str]:
    folder = weights_dir(settings)
    return [f for f in WEIGHTS[model] if not (folder / f).is_file()]


def plan_setup(settings: Settings, *, base_python: list[str] | None, use_uv: bool, torch_index: str | None = None, cpu: bool = False, platform: str = sys.platform) -> list[Step]:
    """The commands `faw stemfission setup` runs, in order."""
    venv = settings.stemfission_home / "venv"
    py = str(python_path(settings))
    steps: list[Step] = []
    if use_uv:
        steps.append(Step("Create Stem Fission's environment (Python 3.13, made by uv)", ["uv", "venv", "--seed", "--python", "3.13", str(venv)]))
    else:
        if not base_python:
            raise RuntimeError("No Python 3.12 or newer found. Install one (python.org, or `uv`) or pass --python.")
        steps.append(Step("Create Stem Fission's environment", [*base_python, "-m", "venv", str(venv)]))
    pip = [py, "-m", "pip", "install", "--disable-pip-version-check"]
    steps.append(Step("Update pip", [*pip, "--upgrade", "pip"]))
    if cpu:
        steps.append(Step("Install PyTorch and torchaudio (CPU only, slow)", [*pip, "torch", "torchaudio", "--index-url", torch_index or "https://download.pytorch.org/whl/cpu"]))
    elif platform == "win32":
        spec, index = WINDOWS_TORCH
        steps.append(Step("Install PyTorch and torchaudio with CUDA 13", [*pip, spec, "torchaudio", "--index-url", torch_index or index]))
    elif torch_index:
        steps.append(Step("Install PyTorch and torchaudio", [*pip, "torch", "torchaudio", "--index-url", torch_index]))
    else:
        steps.append(Step("Install PyTorch and torchaudio", [*pip, "torch", "torchaudio"]))
    steps.append(Step("Install Stem Fission's code (MIT) and the Hugging Face downloader", [*pip, f"stem-fission @ {STEMFISSION_URL}", "huggingface_hub>=0.30"]))
    return steps


def setup(settings: Settings, *, python: str | None = None, torch_index: str | None = None, cpu: bool = False, no_uv: bool = False, dry_run: bool = False) -> int:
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
    print(f"Setting up Stem Fission in {settings.stemfission_home}")
    code = run_steps(steps, dry_run=dry_run)
    if code == 0 and not dry_run:
        print("\nDone. Next: `faw stemfission download` (v1-Large, 4.1 GB), then `faw stemfission check`.")
    return code


DOWNLOAD_SCRIPT = """
import sys
from huggingface_hub import hf_hub_download
repo, folder, *names = sys.argv[1:]
for name in names:
    print(hf_hub_download(repo, name, local_dir=folder), flush=True)
"""


def download(settings: Settings, *, model: str = "v1-Large", dry_run: bool = False) -> int:
    print(LICENCE_NOTE)
    if model not in WEIGHTS:
        print(f"Unknown model {model!r}; choose one of {', '.join(WEIGHTS)}.")
        return 2
    folder = weights_dir(settings)
    todo = missing_weights(settings, model)
    if not todo:
        print(f"\n{model} is already in {folder}.")
        return 0
    cmd = [str(python_path(settings)), "-I", "-c", DOWNLOAD_SCRIPT, HF_REPO, str(folder), *todo]
    print(f"\nDownloading {model} ({len(todo)} files) from {HF_REPO} into {folder}")
    if dry_run:
        print("    " + show(cmd[:3] + ["<download script>", *cmd[4:]]))
        return 0
    if not python_path(settings).is_file():
        print("Stem Fission's environment isn't set up yet. Run `faw stemfission setup` first.")
        return 2
    if subprocess.run(cmd).returncode != 0:
        print("Download incomplete. Run the command again to continue.")
        return 1
    print("Done. Next: `faw stemfission check`.")
    return 0


def find_stemfission(settings: Settings, places: list[Path] | None = None) -> Settings | None:
    """Settings for a Stem Fission whose environment is set up, also looking beside the
    app's code (backend/data/stemfission and the repository's data/stemfission) when
    FAW_STEMFISSION_HOME isn't set, as for DeFormer and the built-in Flash engine."""
    if python_path(settings).is_file():
        return settings
    if os.environ.get("FAW_STEMFISSION_HOME"):
        return None
    if places is None:
        backend = Path(__file__).resolve().parents[1]
        places = [backend / "data" / "stemfission", backend.parent / "data" / "stemfission"]
    for home in places:
        cand = replace(settings, stemfission_home=home.resolve())
        if python_path(cand).is_file():
            return cand
    return None


class StemFissionSeparator:
    """Runs Stem Fission's command-line program in its own environment, one song at a time."""

    def __init__(self, python: Path, weights: Path, model: str = "v1-Large", *, device: str = "cuda", quality: str = "", stems: tuple[str, ...] | None = None, timeout_s: float = 1800):
        if model not in WEIGHTS:
            raise ValueError(f"Unknown Stem Fission model {model!r}; choose one of {', '.join(WEIGHTS)}")
        self.python = Path(python)
        self.weights = Path(weights)
        self.model = model
        self.device = device
        self.quality = quality if quality in QUALITIES else ""
        self.stems = stems
        self.timeout_s = timeout_s
        self.name = f"Stem Fission {model}"
        self.model_id = MODEL_IDS[model]

    @classmethod
    def from_settings(cls, settings: Settings, model: str | None = None, **kw: Any) -> "StemFissionSeparator":
        settings = find_stemfission(settings) or settings
        return cls(python_path(settings), weights_dir(settings), model or settings.stemfission_model, device=settings.stemfission_device, quality=kw.pop("quality", settings.stemfission_quality), **kw)

    def command(self, src: Path, out_dir: Path) -> list[str]:
        cmd = [str(self.python), "-m", "stem_fission.cli", str(src), "--model", self.model, "--output-dir", str(out_dir), "--weights-dir", str(self.weights), "--device", self.device]
        if self.quality:
            cmd += ["--quality", self.quality]
        if self.stems:
            cmd += ["--stems", *self.stems]
        return cmd

    def check(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": False, "engine": "Stem Fission", "model": self.model, "python": str(self.python), "weights": str(self.weights), "licence": "MIT (code and weights)"}
        missing = [f for f in WEIGHTS[self.model] if not (self.weights / f).is_file()]
        if not self.python.is_file():
            out["error"] = "Stem Fission isn't set up. Run `faw stemfission setup`, then `faw stemfission download`."
        elif missing:
            flag = "" if self.model == "v1-Large" else f" --model {self.model}"
            out["error"] = f"Stem Fission {self.model} isn't downloaded. Run `faw stemfission download{flag}`."
        else:
            out["ok"] = True
        return out

    def separate(self, x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        n = len(x)
        with tempfile.TemporaryDirectory(prefix="faw-stemfission-") as d:
            src = Path(d) / "mix.wav"
            out_dir = Path(d) / "stems"
            # Stem Fission works at 44.1 kHz and gives back the input's rate, so send it 44.1 kHz.
            au.write_wav(src, au.resample(au.to_stereo(x), sr, SEP_RATE), SEP_RATE)
            t0 = time.monotonic()
            try:
                proc = subprocess.run(self.command(src, out_dir), capture_output=True, text=True, timeout=self.timeout_s)
            except FileNotFoundError as e:
                raise SeparatorError(f"Can't run Stem Fission ({self.python}): {e}") from e
            except subprocess.TimeoutExpired as e:
                raise SeparatorError(f"Stem Fission took longer than {self.timeout_s:.0f} s and was stopped") from e
            if proc.returncode != 0:
                text = proc.stderr or proc.stdout or ""
                if "out of memory" in text.lower():
                    raise SeparatorError(OOM_HINT)
                tail = "\n".join(text.strip().splitlines()[-8:])
                raise SeparatorError(f"Stem Fission failed (exit code {proc.returncode}):\n{tail}")
            stems = {f.stem: au.fit_length(au.read_audio(f, sr), n) for f in sorted(out_dir.rglob("*.wav"))}
            if not stems:
                raise SeparatorError("Stem Fission wrote no stems")
            self.last_seconds = time.monotonic() - t0
        return stems
