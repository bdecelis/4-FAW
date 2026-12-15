"""`faw flash setup` and `faw flash download`: prepare the built-in Flash engine.

Flash's official code needs Python 3.12 or newer, PyTorch 2.14 and Transformers 5.20,
which would clash with ACE-Step's environment, so Flash gets an environment of its
own (FAW_FLASH_HOME/venv, by default data/flash/venv). Setup installs, in order:

1. PyTorch: on Windows the CUDA 13 build from the PyTorch index (the build the
   official Flash project uses), on Linux the CUDA build from PyPI.
2. The official `acemusic` package (Apache 2.0) at a pinned release, from GitHub.
3. On Linux, the optional flash-linear-attention kernel (a faster DiT). Without it
   Transformers uses its slower PyTorch implementation.

Download fetches only the folders the built-in engine reads (lm/, dit/, decoder/,
about 13 GB) from the official Hugging Face repository, into FAW_FLASH_HOME/models.
The weights are under the ACE Music v1 Flash Community License, so download asks
for --accept-licence after showing what it covers.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass

from .config import Settings

ACEMUSIC_VERSION = "v0.2.2"
ACEMUSIC_URL = "https://github.com/ACE-Music/ACE-Music-V1-Flash/archive/refs/tags/{version}.zip"
HF_REPO = "ACE-Music/ACE-Music-V1-Flash"
LICENCE_URL = "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE"
WINDOWS_TORCH = ("torch==2.14.0", "https://download.pytorch.org/whl/cu130")
CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"

LICENCE_NOTE = f"""\
ACE Music V1 Flash weights are under the ACE Music v1 Flash Community License:
  {LICENCE_URL}
Among its terms: a music service or app offered to others needs a separate written
licence from ACE Music, outputs may not be used to train other models, and real
singers may not be imitated. Read the licence itself; this is not a summary of it.
Pass --accept-licence to download once you have read and accepted it."""


def show(cmd: list[str]) -> str:
    """A command line to show the user, quoted so it can be pasted into a shell."""
    special = set(' <>|&^"\'')
    return " ".join(f'"{a}"' if any(ch in special for ch in a) else a for a in cmd)


@dataclass
class Step:
    what: str
    cmd: list[str]
    optional: bool = False


def _is_312(python: list[str]) -> bool:
    try:
        out = subprocess.run([*python, "-c", "import sys; print(sys.version_info >= (3, 12))"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.returncode == 0 and out.stdout.strip() == "True"


def find_base_python(given: str | None = None, platform: str = sys.platform) -> list[str] | None:
    """A Python 3.12+ to make the venv with: the one given, else the newest found."""
    if given:
        return [given]
    if platform == "win32":
        candidates = [["py", "-3.13"], ["py", "-3.12"], ["python3.13"], ["python3.12"], ["python"]]
    else:
        candidates = [["python3.13"], ["python3.12"], ["python3"]]
    for c in candidates:
        if shutil.which(c[0]) and _is_312(c):
            return c
    return None


def plan_setup(
    settings: Settings,
    *,
    base_python: list[str] | None,
    use_uv: bool,
    torch_index: str | None = None,
    cpu: bool = False,
    platform: str = sys.platform,
    version: str = ACEMUSIC_VERSION,
) -> list[Step]:
    """The commands `faw flash setup` runs, in order (also shown by --dry-run)."""
    venv = settings.flash_home / "venv"
    py = str(settings.flash_python_path())
    steps: list[Step] = []
    if use_uv:
        steps.append(Step("Create the Flash environment (Python 3.13, made by uv)", ["uv", "venv", "--seed", "--python", "3.13", str(venv)]))
    else:
        if not base_python:
            raise RuntimeError("No Python 3.12 or newer found. Install one (python.org, or `uv`) or pass --python.")
        steps.append(Step("Create the Flash environment", [*base_python, "-m", "venv", str(venv)]))
    pip = [py, "-m", "pip", "install", "--disable-pip-version-check"]
    steps.append(Step("Update pip", [*pip, "--upgrade", "pip"]))
    if cpu:
        steps.append(Step("Install PyTorch (CPU only, very slow)", [*pip, "torch>=2.14", "--index-url", torch_index or CPU_TORCH_INDEX]))
    elif platform == "win32":
        spec, index = WINDOWS_TORCH
        steps.append(Step("Install PyTorch with CUDA 13", [*pip, spec, "--index-url", torch_index or index]))
    elif torch_index:
        steps.append(Step("Install PyTorch", [*pip, "torch>=2.14", "--index-url", torch_index]))
    else:
        steps.append(Step("Install PyTorch", [*pip, "torch>=2.14"]))
    steps.append(Step(f"Install ACE Music Flash's code (acemusic {version}, Apache 2.0)", [*pip, f"acemusic @ {ACEMUSIC_URL.format(version=version)}"]))
    if platform.startswith("linux") and not cpu:
        steps.append(Step("Install the faster DiT kernel (optional)", [*pip, "flash-linear-attention>=0.6"], optional=True))
    return steps


def run_steps(steps: list[Step], dry_run: bool = False) -> int:
    for i, st in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {st.what}\n    {show(st.cmd)}", flush=True)
        if dry_run:
            continue
        code = subprocess.run(st.cmd).returncode
        if code != 0:
            if st.optional:
                print(f"    Skipped: this optional step failed (exit code {code}); Flash still runs without it.", flush=True)
                continue
            print(f"    Failed with exit code {code}.", flush=True)
            return code
    return 0


def setup(settings: Settings, *, python: str | None, torch_index: str | None, cpu: bool, no_uv: bool, dry_run: bool) -> int:
    use_uv = not no_uv and not python and shutil.which("uv") is not None
    base = None if use_uv else find_base_python(python)
    if not use_uv and base and not _is_312(base):
        print(f"{' '.join(base)} is older than Python 3.12, which Flash needs.")
        return 2
    try:
        steps = plan_setup(settings, base_python=base, use_uv=use_uv, torch_index=torch_index, cpu=cpu)
    except RuntimeError as e:
        print(e)
        return 2
    print(f"Setting up the built-in Flash engine in {settings.flash_home}")
    code = run_steps(steps, dry_run=dry_run)
    if code == 0 and not dry_run:
        print("\nDone. Next: `faw flash download --accept-licence`, then `faw flash check`.")
    return code


def download(settings: Settings, *, accept_licence: bool, revision: str | None, dry_run: bool) -> int:
    from .models.flash_local import RUNNER

    print(LICENCE_NOTE)
    if not accept_licence:
        return 2
    models = settings.flash_models_path()
    args = ["--download", "--models", str(models), "--repo", HF_REPO]
    if revision:
        args += ["--revision", revision]
    print(f"\nDownloading lm/, dit/ and decoder/ (about 13 GB) from {HF_REPO} into {models}")
    if dry_run:
        print("    " + show([str(settings.flash_python_path()), "-I", str(RUNNER), *args]))
        return 0
    python = settings.flash_python_path()
    if not python.is_file():
        print("The Flash environment isn't set up yet. Run `faw flash setup` first.")
        return 2
    # Run in the foreground so the download's own progress bars show.
    code = subprocess.run([str(python), "-I", str(RUNNER), *args]).returncode
    if code != 0:
        print("Download incomplete. Run the command again to continue where it stopped.")
        return 1
    print("Done. Next: `faw flash check`.")
    return 0
