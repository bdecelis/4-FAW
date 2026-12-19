"""DeFormer: an experimental 12-stem separator (CC BY-NC 4.0, non-commercial).

DeFormer (Meta, https://github.com/facebookresearch/DeFormer) splits a stereo song into
twelve instrument-family stems: drums, bass, vocals, piano, ac_guitar, e_guitar, wind,
pitched_perc, keys, sitar, sfx and strings. That fits Milestone 1c's step of carving
instruments out of Flash's song better than HTDemucs's four or six stems.

Its code and checkpoints are under CC BY-NC 4.0, so the registry puts it in the
non-commercial tier: only experimental projects can use it, and music made with its
stems is not for sale.

It needs PyTorch and torchaudio, so like Flash it gets an environment of its own
(FAW_DEFORMER_HOME/venv, by default data/deformer/venv):

    faw deformer setup                      # the environment and DeFormer's code
    faw deformer download --accept-licence  # deformer_m.pt from Hugging Face (gated)
    faw deformer check

4-FAW runs DeFormer's own command-line program in that environment for each song:

    python -m deformer.cli --ckpt deformer_m.pt song.wav -o out/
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

# DeFormer's code at the commit checked on 19 Dec 2026 (v1.0.0 release).
DEFORMER_COMMIT = "5adac7a7b51dab825457565a207fcfaae3d838cd"
DEFORMER_URL = f"https://github.com/facebookresearch/DeFormer/archive/{DEFORMER_COMMIT}.zip"
HF_REPO = "facebook/DeFormer"
CHECKPOINTS = ("deformer_m.pt", "deformer_s.pt", "deformer_paper_adv.pt", "deformer_paper.pt")
STEMS = ("drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind", "pitched_perc", "keys", "sitar", "sfx", "strings")
MODEL_ID = "deformer"

LICENCE_NOTE = f"""\
DeFormer's code and checkpoints are under Creative Commons Attribution-NonCommercial 4.0
(CC BY-NC 4.0): https://huggingface.co/{HF_REPO}
Non-commercial means not primarily intended for or directed towards commercial advantage
or monetary compensation. 4-FAW only lets experimental projects use DeFormer. Treat any
music made with its stems as not for sale. This is not legal advice.

The checkpoints are gated on Hugging Face. Before downloading:
  1. Open https://huggingface.co/{HF_REPO}, sign in, and accept its access form.
  2. Sign in from DeFormer's environment once (a Hugging Face access token, "read" is enough):
       {{hf}} auth login
Pass --accept-licence to download once you have read and accepted the licence."""


def plan_setup(settings: Settings, *, base_python: list[str] | None, use_uv: bool, torch_index: str | None = None, cpu: bool = False, platform: str = sys.platform) -> list[Step]:
    """The commands `faw deformer setup` runs, in order."""
    venv = settings.deformer_home / "venv"
    py = str(settings.deformer_python_path())
    steps: list[Step] = []
    if use_uv:
        steps.append(Step("Create DeFormer's environment (Python 3.13, made by uv)", ["uv", "venv", "--seed", "--python", "3.13", str(venv)]))
    else:
        if not base_python:
            raise RuntimeError("No Python 3.12 or newer found. Install one (python.org, or `uv`) or pass --python.")
        steps.append(Step("Create DeFormer's environment", [*base_python, "-m", "venv", str(venv)]))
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
    steps.append(Step("Install DeFormer's code (CC BY-NC 4.0) and the Hugging Face downloader", [*pip, f"deformer @ {DEFORMER_URL}", "huggingface_hub>=0.30"]))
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
    print(f"Setting up DeFormer (experimental, non-commercial) in {settings.deformer_home}")
    code = run_steps(steps, dry_run=dry_run)
    if code == 0 and not dry_run:
        print("\nDone. Next: `faw deformer download --accept-licence` (read what it prints first), then `faw deformer check`.")
    return code


def _hf_cli(settings: Settings) -> str:
    scripts = settings.deformer_python_path().parent
    return str(scripts / ("hf.exe" if sys.platform == "win32" else "hf"))


DOWNLOAD_SCRIPT = """
import sys
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
repo, name, folder = sys.argv[1:4]
try:
    print(hf_hub_download(repo, name, local_dir=folder))
except (GatedRepoError, RepositoryNotFoundError) as e:
    print("ACCESS: " + str(e).splitlines()[0], file=sys.stderr)
    sys.exit(3)
"""


def download(settings: Settings, *, accept_licence: bool, checkpoint: str = "deformer_m.pt", dry_run: bool = False) -> int:
    print(LICENCE_NOTE.replace("{hf}", _hf_cli(settings)))
    if not accept_licence:
        return 2
    if checkpoint not in CHECKPOINTS:
        print(f"Unknown checkpoint {checkpoint!r}; choose one of {', '.join(CHECKPOINTS)}.")
        return 2
    folder = settings.deformer_checkpoint_path().parent
    cmd = [str(settings.deformer_python_path()), "-I", "-c", DOWNLOAD_SCRIPT, HF_REPO, checkpoint, str(folder)]
    print(f"\nDownloading {checkpoint} from {HF_REPO} into {folder}")
    if dry_run:
        print("    " + show(cmd[:3] + ["<download script>", *cmd[4:]]))
        return 0
    if not settings.deformer_python_path().is_file():
        print("DeFormer's environment isn't set up yet. Run `faw deformer setup` first.")
        return 2
    code = subprocess.run(cmd).returncode
    if code == 3:
        print(f"Hugging Face refused the download. Accept the access form at https://huggingface.co/{HF_REPO} and run `{_hf_cli(settings)} auth login`, then try again.")
        return 1
    if code != 0:
        print("Download incomplete. Run the command again to continue.")
        return 1
    if checkpoint != settings.deformer_checkpoint_path().name:
        print(f"Set FAW_DEFORMER_CHECKPOINT={folder / checkpoint} to use this checkpoint.")
    print("Done. Next: `faw deformer check`.")
    return 0


def find_deformer(settings: Settings, places: list[Path] | None = None) -> Settings | None:
    """Settings for a DeFormer that is set up, also looking beside the app's code
    (backend/data/deformer and the repository's data/deformer) when FAW_DEFORMER_HOME
    isn't set, as for the built-in Flash engine."""

    def ready(s: Settings) -> bool:
        return s.deformer_python_path().is_file() and s.deformer_checkpoint_path().is_file()

    if ready(settings):
        return settings
    if os.environ.get("FAW_DEFORMER_HOME") or settings.deformer_checkpoint:
        return None
    if places is None:
        backend = Path(__file__).resolve().parents[1]
        places = [backend / "data" / "deformer", backend.parent / "data" / "deformer"]
    for home in places:
        cand = replace(settings, deformer_home=home.resolve())
        if ready(cand):
            return cand
    return None


class DeformerSeparator:
    """Runs DeFormer's command-line program in DeFormer's own environment."""

    name = "DeFormer"
    model_id = MODEL_ID

    def __init__(self, python: Path, checkpoint: Path, *, device: str = "cuda", timeout_s: float = 1800):
        self.python = Path(python)
        self.checkpoint = Path(checkpoint)
        self.device = device
        self.timeout_s = timeout_s

    @classmethod
    def from_settings(cls, settings: Settings) -> "DeformerSeparator":
        settings = find_deformer(settings) or settings
        return cls(settings.deformer_python_path(), settings.deformer_checkpoint_path(), device=settings.deformer_device)

    def command(self, src: Path, out_dir: Path) -> list[str]:
        return [str(self.python), "-m", "deformer.cli", "--ckpt", str(self.checkpoint), str(src), "-o", str(out_dir), "--device", self.device, "--format", "wav"]

    def check(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": False, "engine": "DeFormer", "python": str(self.python), "checkpoint": str(self.checkpoint), "licence": "CC BY-NC 4.0 (experimental projects only)"}
        if not self.python.is_file():
            out["error"] = "DeFormer isn't set up. Run `faw deformer setup`, then `faw deformer download --accept-licence`."
        elif not self.checkpoint.is_file():
            out["error"] = f"No DeFormer checkpoint at {self.checkpoint}. Run `faw deformer download --accept-licence`."
        else:
            out["ok"] = True
        return out

    def separate(self, x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        n = len(x)
        with tempfile.TemporaryDirectory(prefix="faw-deformer-") as d:
            src = Path(d) / "mix.wav"
            out_dir = Path(d) / "stems"
            au.write_wav(src, au.resample(au.to_stereo(x), sr, SEP_RATE), SEP_RATE)
            t0 = time.monotonic()
            try:
                proc = subprocess.run(self.command(src, out_dir), capture_output=True, text=True, timeout=self.timeout_s)
            except FileNotFoundError as e:
                raise SeparatorError(f"Can't run DeFormer ({self.python}): {e}") from e
            except subprocess.TimeoutExpired as e:
                raise SeparatorError(f"DeFormer took longer than {self.timeout_s:.0f} s and was stopped") from e
            if proc.returncode != 0:
                tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-8:])
                raise SeparatorError(f"DeFormer failed (exit code {proc.returncode}):\n{tail}")
            stems = {}
            for f in sorted(out_dir.rglob("*.wav")):
                stems[f.stem] = au.fit_length(au.read_audio(f, sr), n)
            if not stems:
                raise SeparatorError("DeFormer wrote no stems")
            self.last_seconds = time.monotonic() - t0
        return stems
