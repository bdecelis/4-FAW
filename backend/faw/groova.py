"""GroovaMusic Producer: an experimental song generator (academic research licence only).

GroovaMusic (Ant Group, https://github.com/inclusionAI/GroovaMusic) makes a whole song,
sung and played, as one 48 kHz stereo mix from a style prompt and structured lyrics. It
is a song generator like ACE Music Flash, not a separator, and it gives one mix, not
stems: the stems come from a separator after it, as with Flash. It takes no score or
MIDI from 4-FAW; with "score planning" on it writes its own ABC score first and follows
that.

Its code and weights are under the GroovaMusic Academic Research License (its
LICENSE.txt, read 1 Jan 2027): non-commercial academic research only, no commercial use,
no production use or routine operational workflow, no offering it to others as a music
service, and its outputs must not be used to train other AI models. So the registry puts
it in the non-commercial tier: only experimental projects can use it, and what it makes
is not for music you sell or release. Its training data isn't stated (README and model
card, read 1 Jan 2027).

It pins PyTorch 2.9.1 and Transformers 5.3 to 5.8, which clash with Flash's and ACE-Step's
environments, so it gets an environment of its own (FAW_GROOVA_HOME/venv, by default
data/groova/venv):

    faw groova setup                      # the environment, PyTorch and GroovaMusic's code
    faw groova download --accept-licence  # the Producer weights from Hugging Face
    faw groova check
    faw groova song --style "..." --lyrics-file lyrics.txt --out song.wav

GroovaMusic's repository isn't a Python package, so setup downloads its code at a pinned
commit into FAW_GROOVA_HOME/code. 4-FAW runs its own small script (groova_run.py) in that
environment for each song, so the model loads, makes the song and exits, and the GPU is
free again for Flash and ACE-Step.

GPU memory: the README and model card give no figure. The model is a Qwen2.5-1.5B-sized
language model plus a smaller acoustic model and decoder, about 2.2 billion parameters
at bf16 (from its config.py), so about 5 GB of weights; 4-FAW's estimate for a whole run
is 8 to 10 GB. Each run records its real peak (peak_gpu_gb in the step's info).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import audio as au
from .config import Settings
from .flash_setup import Step, _is_312, find_base_python, run_steps, show

# GroovaMusic's code at the commit checked on 1 Jan 2027.
GROOVA_COMMIT = "93e17df9332a83ea4ce8ccafe55381a8af42f783"
GROOVA_URL = f"https://github.com/inclusionAI/GroovaMusic/archive/{GROOVA_COMMIT}.zip"
HF_REPO = "inclusionAI/GroovaMusic"
LICENCE_URL = f"https://github.com/inclusionAI/GroovaMusic/blob/{GROOVA_COMMIT}/LICENSE.txt"
MODEL_ID = "groovamusic-producer"
SR = 48000

# Its requirements.txt at that commit pins these. FlashAttention 2 and SGLang are left
# out: GroovaMusic falls back to PyTorch's own attention without FlashAttention (its
# model/qwen.py), and SGLang is only for its optional faster backend, on Linux.
TORCH = "torch==2.9.1"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
REQUIREMENTS = (
    "transformers>=5.3.0,<=5.8.1",
    "tokenizers==0.22.2",
    "safetensors>=0.5.2,<1",
    "pydantic>=2.10.5,<3",
    "einops>=0.8.2,<1",
    "numpy>=1.26.4,<3",
    "huggingface_hub>=0.30",
)
# Triton lets GroovaMusic compile its flow head (faster). On Windows it's triton-windows,
# whose 3.5 series goes with PyTorch 2.9. Optional: without it the model runs uncompiled.
TRITON_WINDOWS = "triton-windows>=3.5,<3.6"
LINUX_EXTRAS = ("flash-attn==2.8.3.post2", "sglang==0.5.10.post1", "sglang-kernel==0.4.1")

# The files the model loads (groova/model.py, from_pretrained), as its README lists them.
WEIGHT_FILES = (
    "groova/config.json",
    "groova/model.safetensors",
    "groova/tokenizer.json",
    "groova/tokenizer_config.json",
    "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
    "msvae/model.safetensors",
)

LICENCE_NOTE = f"""\
GroovaMusic's code and weights are under the GroovaMusic Academic Research License:
  {LICENCE_URL}
It permits non-commercial academic research only. It prohibits commercial use, use in
production or in a routine operational workflow, offering it to others as a music app or
service, and using its outputs to train, fine-tune or distil other AI models. Decide
whether your use is research before you use it, and treat everything it makes as not
for sale or release. 4-FAW only lets experimental projects use it. Its training data
isn't stated. Read the licence itself; this is not a summary of it, and not legal advice.
Pass --accept-licence to download once you have read and accepted it."""

OOM_HINT = (
    "The GPU ran out of memory. GroovaMusic needs a lot of it (4-FAW's estimate is 8 to 10 GB). "
    "Stop what else is on the GPU (`faw stop` stops ACE-Step; Flash frees it after its render "
    "when its \"Free the GPU afterwards\" setting is on), or lower \"Longest length\", and run the step again."
)

# Section names GroovaMusic's example lyrics use, in lower case: [intro], [verse] and so on.
_TAG = re.compile(r"^\s*\[([^\]]+)\]\s*$")


class GroovaError(RuntimeError):
    """GroovaMusic couldn't make the song; the message says why and what to do."""


def venv_python(settings: Settings) -> Path:
    venv = settings.groova_home / "venv"
    return venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"


def code_dir(settings: Settings) -> Path:
    return settings.groova_home / "code"


def weights_root(settings: Settings) -> Path:
    return settings.groova_home / "weights"


def model_dir(settings: Settings) -> Path:
    """The folder that holds groova/ and msvae/. The model card lists a checkpoint/ folder
    too, so both layouts are accepted."""
    root = weights_root(settings)
    for cand in (root, root / "checkpoint"):
        if (cand / "groova" / "config.json").is_file():
            return cand
    return root


def missing_weights(settings: Settings) -> list[str]:
    folder = model_dir(settings)
    return [f for f in WEIGHT_FILES if not (folder / f).is_file()]


def groova_lyrics(text: str) -> str:
    """4-FAW's lyrics in the form GroovaMusic's example uses: section tags in lower case
    without numbers ([Verse 1] becomes [verse]) and a blank line before each section."""
    out: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        m = _TAG.match(line)
        if m:
            name = re.sub(r"\s*\d+$", "", m.group(1).strip()).lower()
            name = re.sub(r"\s+", "-", name)
            if out and out[-1] != "":
                out.append("")
            out.append(f"[{name}]")
        else:
            out.append(line.strip())
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out).strip()


# -- setup and download ---------------------------------------------------------------------

FETCH_SCRIPT = """
import io, shutil, sys, urllib.request, zipfile
from pathlib import Path
url, dest = sys.argv[1], Path(sys.argv[2])
data = urllib.request.urlopen(url, timeout=300).read()
with zipfile.ZipFile(io.BytesIO(data)) as z:
    top = z.namelist()[0].split("/")[0]
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    z.extractall(tmp)
shutil.rmtree(dest, ignore_errors=True)
(tmp / top).replace(dest)
shutil.rmtree(tmp, ignore_errors=True)
print(dest)
"""


def plan_setup(settings: Settings, *, base_python: list[str] | None, use_uv: bool, torch_index: str | None = None, linux_extras: bool = False, platform: str = sys.platform) -> list[Step]:
    """The commands `faw groova setup` runs, in order (also shown by --dry-run)."""
    venv = settings.groova_home / "venv"
    py = str(venv_python(settings))
    steps: list[Step] = []
    if use_uv:
        steps.append(Step("Create GroovaMusic's environment (Python 3.12, made by uv)", ["uv", "venv", "--seed", "--python", "3.12", str(venv)]))
    else:
        if not base_python:
            raise RuntimeError("No Python 3.12 or newer found. Install one (python.org, or `uv`) or pass --python.")
        steps.append(Step("Create GroovaMusic's environment", [*base_python, "-m", "venv", str(venv)]))
    pip = [py, "-m", "pip", "install", "--disable-pip-version-check"]
    steps.append(Step("Update pip", [*pip, "--upgrade", "pip"]))
    steps.append(Step("Install PyTorch 2.9.1 with CUDA 12.8 (the version GroovaMusic pins)", [*pip, TORCH, "--index-url", torch_index or TORCH_INDEX]))
    steps.append(Step("Install GroovaMusic's other requirements and the Hugging Face downloader", [*pip, *REQUIREMENTS]))
    steps.append(Step("Download GroovaMusic's code (academic research licence) at the checked commit", [py, "-I", "-c", FETCH_SCRIPT, GROOVA_URL, str(code_dir(settings))]))
    if platform == "win32":
        steps.append(Step("Install Triton for Windows (optional: compiles the model's flow head, faster)", [*pip, TRITON_WINDOWS], optional=True))
    elif linux_extras:
        steps.append(Step("Install FlashAttention 2 and SGLang (optional: the faster sglang backend)", [*pip, *LINUX_EXTRAS], optional=True))
    return steps


def setup(settings: Settings, *, python: str | None = None, torch_index: str | None = None, no_uv: bool = False, linux_extras: bool = False, dry_run: bool = False) -> int:
    print(LICENCE_NOTE.rsplit("\nPass --accept-licence", 1)[0])
    print()
    use_uv = not no_uv and not python and shutil.which("uv") is not None
    base = None if use_uv else find_base_python(python)
    if not use_uv and base and not _is_312(base):
        print(f"{' '.join(base)} is older than Python 3.12.")
        return 2
    try:
        steps = plan_setup(settings, base_python=base, use_uv=use_uv, torch_index=torch_index, linux_extras=linux_extras)
    except RuntimeError as e:
        print(e)
        return 2
    print(f"Setting up GroovaMusic (experimental, academic research licence) in {settings.groova_home}")
    code = run_steps(steps, dry_run=dry_run)
    if code == 0 and not dry_run:
        print("\nDone. Next: `faw groova download --accept-licence` (read what it prints first), then `faw groova check`.")
    return code


DOWNLOAD_SCRIPT = """
import sys
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
repo, folder, commit = sys.argv[1:4]
try:
    print(snapshot_download(repo, local_dir=folder, revision=commit or None, allow_patterns=["groova/*", "msvae/*", "checkpoint/*", "LICENSE*", "README.md"]))
except (GatedRepoError, RepositoryNotFoundError) as e:
    print("ACCESS: " + str(e).splitlines()[0], file=sys.stderr)
    sys.exit(3)
"""


def download(settings: Settings, *, accept_licence: bool, revision: str | None = None, dry_run: bool = False) -> int:
    print(LICENCE_NOTE)
    if not accept_licence:
        return 2
    folder = weights_root(settings)
    if not missing_weights(settings):
        print(f"\nGroovaMusic Producer is already in {model_dir(settings)}.")
        return 0
    cmd = [str(venv_python(settings)), "-I", "-c", DOWNLOAD_SCRIPT, HF_REPO, str(folder), revision or ""]
    print(f"\nDownloading GroovaMusic Producer from {HF_REPO} into {folder} (about 5 GB; the model card gives no sizes)")
    if dry_run:
        print("    " + show(cmd[:3] + ["<download script>", *cmd[4:]]))
        return 0
    if not venv_python(settings).is_file():
        print("GroovaMusic's environment isn't set up yet. Run `faw groova setup` first.")
        return 2
    code = subprocess.run(cmd).returncode
    if code == 3:
        print(f"Hugging Face refused the download. If https://huggingface.co/{HF_REPO} asks you to accept a form, accept it and sign in from GroovaMusic's environment (hf auth login), then try again.")
        return 1
    if code != 0:
        print("Download incomplete. Run the command again to continue.")
        return 1
    left = missing_weights(settings)
    if left:
        print(f"The download finished but these files aren't there: {', '.join(left)}. The Hugging Face repository may have changed its layout.")
        return 1
    print("Done. Next: `faw groova check`.")
    return 0


def find_groova(settings: Settings, places: list[Path] | None = None) -> Settings | None:
    """Settings for a GroovaMusic whose environment is set up, also looking beside the
    app's code (backend/data/groova and the repository's data/groova) when
    FAW_GROOVA_HOME isn't set, as for Stem Fission and DeFormer."""
    if venv_python(settings).is_file():
        return settings
    if os.environ.get("FAW_GROOVA_HOME"):
        return None
    if places is None:
        backend = Path(__file__).resolve().parents[1]
        places = [backend / "data" / "groova", backend.parent / "data" / "groova"]
    for home in places:
        cand = replace(settings, groova_home=home.resolve())
        if venv_python(cand).is_file():
            return cand
    return None


# -- running ----------------------------------------------------------------------------------


@dataclass
class GroovaResult:
    audio: np.ndarray
    info: dict[str, Any]
    abc: str = ""


class GroovaGenerator:
    """Runs groova_run.py in GroovaMusic's own environment, one song at a time."""

    name = "GroovaMusic Producer"
    model_id = MODEL_ID

    def __init__(self, python: Path, code: Path, model: Path, *, device: str = "cuda", backend: str = "native", compile: str = "auto", timeout_s: float = 3600):
        self.python = Path(python)
        self.code = Path(code)
        self.model = Path(model)
        self.device = device
        self.backend = backend if backend in ("native", "sglang") else "native"
        self.compile = compile if compile in ("auto", "on", "off") else "auto"
        self.timeout_s = timeout_s

    @classmethod
    def from_settings(cls, settings: Settings, **kw: Any) -> "GroovaGenerator":
        settings = find_groova(settings) or settings
        kw.setdefault("backend", settings.groova_backend)
        kw.setdefault("compile", settings.groova_compile)
        return cls(venv_python(settings), code_dir(settings), model_dir(settings), device=settings.groova_device, **kw)

    def command(self, job: Path, out: Path) -> list[str]:
        script = Path(__file__).with_name("groova_run.py")
        return [
            str(self.python), "-I", str(script),
            "--code-dir", str(self.code), "--model-dir", str(self.model),
            "--job", str(job), "--out", str(out),
            "--backend", self.backend, "--compile", self.compile, "--device", self.device,
        ]  # fmt: skip

    def check(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": False,
            "engine": "GroovaMusic Producer",
            "python": str(self.python),
            "code": str(self.code),
            "weights": str(self.model),
            "licence": "GroovaMusic Academic Research License (non-commercial academic research only; experimental projects only)",
        }
        missing = [f for f in WEIGHT_FILES if not (self.model / f).is_file()]
        if not self.python.is_file():
            out["error"] = "GroovaMusic isn't set up. Run `faw groova setup`, then `faw groova download --accept-licence`."
        elif not (self.code / "groova" / "__init__.py").is_file():
            out["error"] = f"GroovaMusic's code isn't in {self.code}. Run `faw groova setup` again."
        elif missing:
            out["error"] = "GroovaMusic Producer isn't downloaded. Run `faw groova download --accept-licence`."
        else:
            out["ok"] = True
        return out

    def generate(self, style_prompt: str, lyrics: str, *, seed: int = 42, max_seconds: float = 240, cot: bool = False, steps: int = 40, cfg: float = 1.5) -> GroovaResult:
        text = groova_lyrics(lyrics)
        if not text:
            raise GroovaError("GroovaMusic needs lyrics: connect a Lyrics step with [verse] / [chorus] tags.")
        job = {"style_prompt": style_prompt.strip(), "lyrics": text, "seed": int(seed), "max_seconds": float(max_seconds), "cot": bool(cot), "steps": int(steps), "cfg": float(cfg)}
        with tempfile.TemporaryDirectory(prefix="faw-groova-") as d:
            job_path = Path(d) / "job.json"
            job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
            out = Path(d) / "song.wav"
            t0 = time.monotonic()
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
            try:
                proc = subprocess.run(self.command(job_path, out), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=self.timeout_s, env=env)
            except FileNotFoundError as e:
                raise GroovaError(f"Can't run GroovaMusic ({self.python}): {e}") from e
            except subprocess.TimeoutExpired as e:
                raise GroovaError(f"GroovaMusic took longer than {self.timeout_s:.0f} s and was stopped") from e
            text_out = (proc.stderr or "") + "\n" + (proc.stdout or "")
            if proc.returncode != 0:
                if "out of memory" in text_out.lower():
                    raise GroovaError(OOM_HINT)
                if "exceeds combined max_length" in text_out:
                    raise GroovaError("The lyrics, the score and the song's length are too long together for GroovaMusic. Lower \"Longest length\", shorten the lyrics or turn score planning off.")
                tail = "\n".join(text_out.strip().splitlines()[-8:])
                raise GroovaError(f"GroovaMusic failed (exit code {proc.returncode}):\n{tail}")
            if not out.is_file():
                raise GroovaError("GroovaMusic finished but wrote no song")
            info: dict[str, Any] = {}
            for line in (proc.stdout or "").splitlines():
                if line.startswith("FAW_RESULT "):
                    try:
                        info = json.loads(line[len("FAW_RESULT ") :])
                    except ValueError:
                        pass
            info["seconds"] = round(time.monotonic() - t0, 1)
            abc_path = out.with_suffix(".abc")
            abc = abc_path.read_text(encoding="utf-8") if abc_path.is_file() else ""
            audio = au.read_audio(out, SR)
        return GroovaResult(audio, info, abc)
