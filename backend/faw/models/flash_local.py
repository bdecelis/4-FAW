"""Built-in ACE Music V1 Flash engine: 4-FAW runs Flash itself, with no ACE Music app.

`faw flash setup` makes a separate Python environment (Flash needs Python 3.12 or
newer and PyTorch 2.14, while 4-FAW runs on 3.11) with the official, Apache-2.0
`acemusic` package, and `faw flash download` fetches the model folders. For each
render this adapter starts `faw/flash_runner.py` with that environment's Python. The
runner loads the models in plain PyTorch (the language model in stock Transformers,
so no vLLM), renders one song and exits, which frees the GPU for ACE-Step.

This follows the way ComfyUI runs Flash inside its own process, but reuses Flash's own
code rather than ComfyUI's (which is GPL-3.0). The weights are still under the ACE
Music v1 Flash Community License (see the registry entry "ace-music-v1-flash").
"""

from __future__ import annotations

import re

import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import audio as au
from ..config import Settings
from ..project_store import Grid
from .base import GenResult, Progress
from .flash_api import MODEL_ID, FlashError

RUNNER = Path(__file__).resolve().parent.parent / "flash_runner.py"
MODEL_FOLDERS = ("lm", "dit", "decoder")
SETUP_HINT = "Run `faw flash setup` and then `faw flash download --accept-licence` (see docs/flash-engine.md)."


def builtin_ready(settings: Settings) -> bool:
    """True once the Flash environment and the three model folders are in place."""
    models = settings.flash_models_path()
    return settings.flash_python_path().is_file() and all((models / f / "config.json").is_file() for f in MODEL_FOLDERS)


def _site_packages(python: Path) -> list[Path]:
    """The site-packages folders of the environment a Python belongs to."""
    root = python.parent.parent
    return [root / "Lib" / "site-packages", *sorted(root.glob("lib/python3*/site-packages"))]


def installed(settings: Settings, package: str) -> bool:
    """Whether an import package is installed in the Flash environment (no Python started)."""
    return any((sp / package / "__init__.py").is_file() for sp in _site_packages(settings.flash_python_path()))


def lm_backend_for(settings: Settings) -> str:
    """The language-model runtime to use: the setting, or with "auto" the fastest one that
    the Flash environment has: vLLM, else nanovllm (needs Triton), else plain Transformers."""
    want = settings.flash_lm_backend.strip().lower() or "auto"
    if want != "auto":
        return want
    if installed(settings, "vllm"):
        return "vllm"
    if installed(settings, "triton") and installed(settings, "compressed_tensors"):
        return "nanovllm"
    return "transformers"


def find_builtin(settings: Settings, places: list[Path] | None = None) -> Settings | None:
    """Settings for a built-in engine that is ready, or None.

    The default Flash home is data/flash under the folder faw runs from, so an engine set
    up from backend/ isn't found when faw runs from the repository root, or the other way
    round. When no Flash folder was set explicitly, this also looks beside the app's code:
    backend/data/flash and the repository's data/flash.
    """
    if builtin_ready(settings):
        return settings
    if os.environ.get("FAW_FLASH_HOME") or settings.flash_python or settings.flash_models:
        return None
    if places is None:
        backend = Path(__file__).resolve().parents[2]
        places = [backend / "data" / "flash", backend.parent / "data" / "flash"]
    for home in places:
        if home.resolve() == settings.flash_home.resolve():
            continue
        cand = replace(settings, flash_home=home.resolve())
        if builtin_ready(cand):
            return cand
    return None


class _Proc:
    """A child process whose whole process tree can be stopped (the runner starts two workers)."""

    def __init__(self, cmd: list[str], cwd: Path | None = None):
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        kw: dict[str, Any] = {}
        if os.name == "nt":
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        else:
            kw["start_new_session"] = True
        self.p = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            **kw,
        )
        self.out: deque[str] = deque(maxlen=200)
        self.err: deque[str] = deque(maxlen=200)
        self._threads = [
            threading.Thread(target=self._pump, args=(self.p.stdout, self.out), daemon=True),
            threading.Thread(target=self._pump, args=(self.p.stderr, self.err), daemon=True),
        ]
        for t in self._threads:
            t.start()

    @staticmethod
    def _pump(stream, sink: deque) -> None:
        for line in iter(stream.readline, ""):
            sink.append(line.rstrip("\r\n"))
        stream.close()

    def stop(self, grace_s: float = 30.0) -> None:
        """Ask the runner to close its workers; kill the whole tree if it doesn't."""
        if self.p.poll() is not None:
            return
        try:
            if os.name == "nt":
                self.p.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
            else:
                os.killpg(self.p.pid, signal.SIGTERM)
            self.p.wait(timeout=grace_s)
        except (subprocess.TimeoutExpired, OSError):
            pass
        if self.p.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.p.pid)], capture_output=True)
            else:
                try:
                    os.killpg(self.p.pid, signal.SIGKILL)
                except OSError:
                    pass
            self.p.wait(timeout=10)

    def finish(self) -> None:
        for t in self._threads:
            t.join(timeout=5)

    def result(self) -> dict[str, Any]:
        """The runner's last stdout line is its JSON result."""
        for line in reversed(self.out):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
        return {}

    def tail(self, n: int = 12) -> str:
        return "\n".join(list(self.err)[-n:] or list(self.out)[-n:])


def run_runner(
    python: Path,
    args: list[str],
    *,
    timeout_s: float,
    progress: Progress | None = None,
    label: str = "Flash",
    runner: Path = RUNNER,
) -> dict[str, Any]:
    """Run flash_runner.py with the Flash environment's Python and return its JSON result."""
    if not Path(python).is_file():
        raise FlashError(f"The Flash environment's Python isn't at {python}. {SETUP_HINT}")
    # -I: ignore PYTHONPATH and the script's folder, so only the Flash environment is seen.
    proc = _Proc([str(python), "-I", str(runner), *args])
    started = time.monotonic()
    try:
        while proc.p.poll() is None:
            el = time.monotonic() - started
            if el > timeout_s:
                proc.stop()
                raise FlashError(f"{label} timed out after {timeout_s:.0f}s and was stopped")
            if progress:
                progress(min(0.9, 0.05 + el / 240), f"{label}: running ({el:.0f}s)")
            time.sleep(0.5)
    except BaseException:
        proc.stop(grace_s=10)
        raise
    finally:
        proc.finish()
    res = proc.result()
    if not res:
        raise FlashError(f"{label} ended (exit code {proc.p.returncode}) without a result:\n{proc.tail()}")
    return res


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", text.split("+")[0])[:3])


def older_than(installed: str | None, wanted: str) -> bool:
    """Whether an installed acemusic version is older than the one 4-FAW pins."""
    if not installed:
        return False
    try:
        return _version(installed) < _version(wanted)
    except ValueError:
        return False


class LocalFlash:
    """Same interface as FlashModel (the service adapter), with Flash run by 4-FAW itself."""

    MODEL_ID = MODEL_ID
    ENGINE = "builtin"

    def __init__(self, settings: Settings, runner: Path = RUNNER, keep_sessions: bool = False):
        self.s = settings
        self.runner = runner
        self.keep_sessions = keep_sessions

    def _model_args(self, lm_backend: str | None = None) -> list[str]:
        lm = lm_backend or lm_backend_for(self.s)
        args = ["--models", str(self.s.flash_models_path()), "--backend", "pytorch", "--lm-backend", lm]
        if self.s.flash_bits and lm != "transformers":
            args += ["--bits", str(self.s.flash_bits)]
        if self.s.flash_staged:
            args.append("--staged")
        return args

    def check(self) -> dict[str, Any]:
        python = self.s.flash_python_path()
        if not python.is_file():
            return {"ok": False, "engine": self.ENGINE, "detail": f"The built-in Flash engine isn't set up. {SETUP_HINT}"}
        try:
            res = run_runner(python, ["--check", "--models", str(self.s.flash_models_path())], timeout_s=300, runner=self.runner, label="Flash check")
        except FlashError as e:
            return {"ok": False, "engine": self.ENGINE, "detail": str(e)}
        res["engine"] = self.ENGINE
        res["lm_backend"] = lm_backend_for(self.s)
        from ..flash_setup import ACEMUSIC_VERSION

        if older_than(res.get("acemusic"), ACEMUSIC_VERSION):
            res["outdated"] = True
            res["update_hint"] = (
                f"Flash's code here is acemusic {res.get('acemusic')}; 4-FAW now uses {ACEMUSIC_VERSION.lstrip('v')}."
                " Run `faw flash setup` again to update it (the models stay)."
            )
        if res.get("missing_models"):
            res["detail"] = f"Model folders missing: {', '.join(res['missing_models'])}. Run `faw flash download --accept-licence`."
        elif res.get("torch") and not res.get("cuda"):
            res["detail"] = "PyTorch can't see a CUDA GPU, so Flash would run on the CPU (very slow)."
        return res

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
        style: Any = None,
    ) -> GenResult:
        if style is not None:
            # A style clip lives in ACE Music's library, which only the app or service keeps.
            raise FlashError(
                "Taking the style from a song needs the ACE Music app or service (0.4.4 or newer) with its audio encoder;"
                " the built-in engine can't do it. Start the service and set FAW_FLASH_ENGINE=service for this run."
            )
        body: dict[str, Any] = {
            "caption": caption[:1000],
            "lyrics": lyrics,
            "score": abc,
            "bpm": round(grid.bpm, 2),
            "keyscale": grid.key,
            "timesignature": str(grid.beats_per_bar),
            "duration": round(grid.duration_s, 3),
        }
        if seed is not None and seed >= 0:
            body["seed"] = int(seed)
        sessions = self.s.flash_home / "sessions"
        sessions.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=sessions, prefix="req-") as tmp:
            req = Path(tmp) / "request.json"
            req.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
            lm = lm_backend_for(self.s)
            fallback = ""
            if progress:
                progress(0.02, f"Flash: loading the models (language model on {lm})")
            res = self._run(req, sessions, lm, progress)
            # A faster runtime that fails (a missing kernel, a GPU it doesn't support) is
            # retried once on plain Transformers, unless it was chosen explicitly.
            if not res.get("ok") and lm != "transformers" and self.s.flash_lm_backend.strip().lower() in ("", "auto"):
                fallback = f"{lm} failed ({res.get('error', res.get('status', 'failed'))}), so Transformers was used"
                if progress:
                    progress(0.03, f"Flash: {lm} failed, trying again with Transformers")
                lm = "transformers"
                res = self._run(req, sessions, lm, progress)
        if not res.get("ok"):
            where = f" Logs: {res['session']}/logs" if res.get("session") else ""
            raise FlashError(f"Flash render {res.get('status', 'failed')}: {res.get('error', '')}.{where}")
        wav = Path(res["wav"])
        audio = au.fit_length(au.read_audio(wav, grid.sample_rate), grid.length)
        if not self.keep_sessions:
            shutil.rmtree(res.get("session") or wav.parent, ignore_errors=True)
        if progress:
            progress(1.0, "Flash: done")
        used_seed = res.get("seed", body.get("seed"))
        return GenResult(
            audio=audio,
            seed=int(used_seed) if used_seed is not None else -1,
            model_id=MODEL_ID,
            settings={k: v for k, v in body.items() if k not in ("lyrics", "score")} | {"engine": self.ENGINE},
            info={"engine": self.ENGINE, "lm_backend": lm, "lm_fallback": fallback, "staged": self.s.flash_staged},
        )

    def _run(self, req: Path, sessions: Path, lm: str, progress: Progress | None) -> dict[str, Any]:
        """One render; a failure comes back as {"ok": False, ...} except a timeout, which raises."""
        try:
            return run_runner(
                self.s.flash_python_path(),
                ["--request", str(req), "--out", str(sessions), "--quiet", *self._model_args(lm)],
                timeout_s=self.s.flash_timeout_s,
                progress=progress,
                runner=self.runner,
            )
        except FlashError as e:
            if "timed out" in str(e):
                raise
            return {"ok": False, "status": "failed", "error": str(e)}

    def release(self) -> None:
        """Nothing to do: the models leave the GPU when each render's process ends."""
