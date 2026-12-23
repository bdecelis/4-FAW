"""ACE Music V1 Flash in C++: acemusic.cpp (https://github.com/betweentwomidnights/acemusic.cpp).

acemusic.cpp (MIT code) runs Flash natively on CUDA or Vulkan, with no Python, from
GGUF conversions of the official weights (the int8 language model, the DiT and the
decoder). Its driver follows an ABC score, so 4-FAW hands it the same score and lyrics
as the Python engines:

    acemusic-generate "<caption>" --out DIR --models MODELS --score song.abc \\
        --lyrics lyrics.txt --language en --seconds 40 --max-seconds 44 \\
        --bpm 96 --key "E minor" --meter 4 --meter-denominator 4 --seed 1234

and reads DIR/output.wav (on failure, DIR/driver-error.txt). The Flash weights keep the
ACE Music v1 Flash Community License; acemusic.cpp's own licence covers only its code.

With FAW_FLASH_ENGINE=auto this engine comes first once FAW_ACEMUSIC_DIR holds the
program and its models; if a render fails, the Python built-in engine renders instead.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .. import audio as au
from ..config import Settings
from ..project_store import Grid
from .base import GenResult, Progress
from .flash_api import MODEL_ID, FlashError

MODEL_FILES = ("lm-int8.gguf", "dit.gguf", "decoder.gguf")
EXE = "acemusic-generate.exe" if os.name == "nt" else "acemusic-generate"


def exe_path(settings: Settings) -> Path | None:
    """acemusic-generate in FAW_ACEMUSIC_DIR (or its bin/), if there."""
    if not settings.acemusic_dir:
        return None
    root = Path(settings.acemusic_dir)
    for p in (root / EXE, root / "bin" / EXE, root / "build" / "bin" / "Release" / EXE, root / "build" / "bin" / EXE):
        if p.is_file():
            return p
    return None


def missing_models(settings: Settings) -> list[str]:
    models = settings.acemusic_models_path()
    return [f for f in MODEL_FILES if not (models / f).is_file()]


def cpp_ready(settings: Settings) -> bool:
    return exe_path(settings) is not None and not missing_models(settings)


class AceMusicCppFlash:
    MODEL_ID = MODEL_ID
    ENGINE = "cpp"

    def __init__(self, settings: Settings, poll_s: float = 1.0):
        self.s = settings
        self.poll_s = poll_s

    def command(self, *, caption: str, out: Path, score: Path, lyrics: Path | None, grid: Grid, seed: int | None) -> list[str]:
        exe = exe_path(self.s)
        if exe is None:
            raise FlashError("acemusic.cpp isn't set up: set FAW_ACEMUSIC_DIR to the folder holding acemusic-generate (see docs/getting-started-windows.md).")
        seconds = round(grid.duration_s, 2)
        cmd = [
            str(exe), caption[:1000],
            "--out", str(out),
            "--models", str(self.s.acemusic_models_path()),
            "--score", str(score),
            "--seconds", f"{seconds}",
            "--max-seconds", f"{round(seconds + max(2.0, seconds * 0.1), 2)}",
            "--bpm", str(int(round(grid.bpm))),
            "--key", grid.key,
            "--meter", str(grid.beats_per_bar),
            "--meter-denominator", "4",
        ]
        if lyrics is not None:
            cmd += ["--lyrics", str(lyrics), "--language", "en"]
        if seed is not None and seed >= 0:
            cmd += ["--seed", str(int(seed))]
        return cmd

    def check(self) -> dict[str, Any]:
        exe = exe_path(self.s)
        out: dict[str, Any] = {"engine": self.ENGINE, "program": str(exe) if exe else None, "models": str(self.s.acemusic_models_path())}
        if exe is None:
            out.update(ok=False, detail="acemusic.cpp isn't set up: set FAW_ACEMUSIC_DIR to the folder holding acemusic-generate.")
            return out
        miss = missing_models(self.s)
        if miss:
            out.update(ok=False, detail=f"acemusic.cpp's models are missing ({', '.join(miss)}): run `faw native models acemusic`.")
            return out
        try:
            proc = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=30)
            out["ok"] = proc.returncode == 0
            if not out["ok"]:
                out["detail"] = (proc.stderr or proc.stdout).strip()[-400:]
        except (OSError, subprocess.TimeoutExpired) as e:
            out.update(ok=False, detail=f"Can't run {exe}: {e}")
        return out

    def render(
        self,
        *,
        abc: str,
        caption: str,
        lyrics: str,
        grid: Grid,
        seed: int | None = None,
        parts: Any = None,  # used only by the mock
        progress: Progress | None = None,
    ) -> GenResult:
        work = Path(tempfile.mkdtemp(prefix="faw-acemusic-"))
        try:
            score = work / "song.abc"
            score.write_text(abc, encoding="utf-8")
            lyr = None
            if lyrics.strip():
                lyr = work / "lyrics.txt"
                lyr.write_text(lyrics, encoding="utf-8")
            out = work / "run"
            cmd = self.command(caption=caption, out=out, score=score, lyrics=lyr, grid=grid, seed=seed)
            env = dict(os.environ)
            if self.s.acemusic_device:
                env["ACEMUSIC_DEVICE"] = self.s.acemusic_device
            if progress:
                progress(0.02, "Flash (acemusic.cpp): starting")
            started = time.monotonic()
            log = work / "acemusic.log"
            with open(log, "wb") as fh:
                try:
                    proc = subprocess.Popen(cmd, cwd=str(work), env=env, stdout=fh, stderr=subprocess.STDOUT)
                except OSError as e:
                    raise FlashError(f"Can't run acemusic.cpp ({cmd[0]}): {e}") from e
                while proc.poll() is None:
                    el = time.monotonic() - started
                    if el > self.s.flash_timeout_s:
                        proc.kill()
                        proc.wait()
                        raise FlashError(f"acemusic.cpp took longer than {self.s.flash_timeout_s:.0f}s and was stopped")
                    if progress:
                        progress(min(0.95, 0.05 + el / 300), f"Flash (acemusic.cpp): running ({el:.0f}s)")
                    time.sleep(self.poll_s)
            code = proc.returncode
            tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-8:]
            wav = out / "output.wav"
            if code != 0 or not wav.is_file():
                err = out / "driver-error.txt"
                why = err.read_text(encoding="utf-8", errors="replace").strip() if err.is_file() else "\n".join(tail)
                raise FlashError(f"acemusic.cpp failed (exit code {code}): {why}")
            audio = au.fit_length(au.read_audio(wav, grid.sample_rate), grid.length)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        if progress:
            progress(1.0, "Flash: done")
        return GenResult(
            audio=audio,
            seed=int(seed) if seed is not None else -1,
            model_id=MODEL_ID,
            settings={"caption": caption[:1000], "engine": self.ENGINE, "bpm": grid.bpm, "keyscale": grid.key},
            info={"engine": self.ENGINE, "seconds": round(time.monotonic() - started, 1)},
        )

    def release(self) -> None:
        """Nothing to do: the program exits after each render."""


class FallbackFlash:
    """A faster engine first; if a render fails, a second engine renders instead."""

    MODEL_ID = MODEL_ID

    def __init__(self, primary: Any, fallback: Any | None):
        self.primary = primary
        self.fallback = fallback
        self.ENGINE = primary.ENGINE

    def check(self) -> dict[str, Any]:
        res = self.primary.check()
        if self.fallback is not None:
            res["fallback"] = getattr(self.fallback, "ENGINE", "?")
        return res

    def render(self, **kw: Any) -> GenResult:
        try:
            return self.primary.render(**kw)
        except FlashError as e:
            if self.fallback is None:
                raise
            progress = kw.get("progress")
            if progress:
                progress(0.03, f"Flash ({self.primary.ENGINE}) failed, rendering with the {self.fallback.ENGINE} engine instead")
            res = self.fallback.render(**kw)
            res.info["engine_fallback"] = f"{self.primary.ENGINE} failed ({str(e)[:300]}), so the {self.fallback.ENGINE} engine rendered"
            return res

    def release(self) -> None:
        if self.fallback is not None:
            self.fallback.release()
