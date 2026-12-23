"""`faw start`, `faw stop`, `faw status` and `faw run`: start what a test run needs.

A real run talks to up to three programs besides 4-FAW itself:

- ACE-Step 1.5's API server (needed by Milestones 1, 1b and 1c). `faw start` starts it
  in FAW_ACESTEP_DIR with FAW_ACESTEP_START (default `uv run acestep-api`) and the model
  FAW_ACESTEP_CONFIG (default acestep-v15-base), in a window of its own on Windows.
- Ollama, for the language-model planner. Optional: without it the planner falls back
  to its rule-based score. Started with `ollama serve` if Ollama is installed.
- ACE Music Flash: the built-in engine needs nothing started, because each render starts
  and stops it. Only the service engine (the ACE Music app) is started, with
  `acemusic service start`.

Each one is checked first and left alone if it already answers. `faw stop` stops only
what `faw start` started. `faw run m1c ...` starts everything, then runs the command.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from .config import Settings

NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)


@dataclass
class Service:
    name: str
    why: str
    check: Callable[[], dict[str, Any]]
    cmd: list[str] | None = None  # how to start it; None when it can't be started from here
    cwd: Path | None = None
    env: dict[str, str] = field(default_factory=dict)
    required: bool = True
    hint: str = ""  # what to do when it can't be started
    detached: bool = False  # the command starts the service and returns (acemusic service start)


def _state_file(settings: Settings) -> Path:
    return settings.data_dir / "run" / "services.json"


def _read_state(settings: Settings) -> dict[str, Any]:
    try:
        return json.loads(_state_file(settings).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_state(settings: Settings, state: dict[str, Any]) -> None:
    f = _state_file(settings)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _split(command: str) -> list[str]:
    return shlex.split(command, posix=os.name != "nt")


def _http_ok(url: str) -> Callable[[], dict[str, Any]]:
    def check() -> dict[str, Any]:
        try:
            r = httpx.get(url, timeout=3.0)
            return {"ok": r.status_code < 500}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "detail": str(e)}

    return check


def _acestep_python_service(settings: Settings) -> Service:
    """ACE-Step's own Python API server (uv run acestep-api in FAW_ACESTEP_DIR)."""
    from .models.acestep_api import AceStepModel

    ace = AceStepModel(settings)
    ace_dir = Path(settings.acestep_dir) if settings.acestep_dir else None
    cmd = _split(settings.acestep_start) if settings.acestep_start else None
    hint = ""
    if ace_dir is None:
        hint = 'Set the ACE-Step folder once: faw settings set ACESTEP_DIR "C:\\path\\to\\ACE-Step-1.5"'
        cmd = None
    elif not ace_dir.is_dir():
        hint = f"FAW_ACESTEP_DIR is {ace_dir}, which isn't a folder. Set it to where you cloned ACE-Step-1.5."
        cmd = None
    elif cmd and shutil.which(cmd[0]) is None:
        hint = f"{cmd[0]!r} isn't on the PATH, so ACE-Step can't be started. Install uv (see README, step 2) or set FAW_ACESTEP_START."
        cmd = None
    return Service(
        "ACE-Step",
        f"music model API at {settings.acestep_url}",
        ace.check,
        cmd=cmd,
        cwd=ace_dir,
        env={"ACESTEP_CONFIG_PATH": settings.acestep_config},
        hint=hint,
    )


def _acestep_cpp_service(settings: Settings) -> Service:
    """acestep.cpp's ace-server, on the port in FAW_ACESTEP_CPP_URL."""
    from urllib.parse import urlparse

    from .models.acestep_cpp import AceStepCppModel, exe_path, missing_models

    exe = exe_path(settings)
    url = urlparse(settings.acestep_cpp_url)
    cmd = None
    hint = ""
    miss = missing_models(settings)
    if exe is None:
        hint = 'Set the acestep.cpp folder once: faw settings set ACESTEP_CPP_DIR "C:\\path\\to\\acestep.cpp" (see docs/getting-started-windows.md).'
    elif miss:
        hint = f"acestep.cpp's models are missing ({', '.join(miss)}): run `faw native models acestep`."
    else:
        cmd = [str(exe), "--models", str(settings.acestep_cpp_models_path()), "--host", url.hostname or "127.0.0.1", "--port", str(url.port or 8085)]
    return Service(
        "ACE-Step",
        f"music model (acestep.cpp's ace-server) at {settings.acestep_cpp_url}",
        AceStepCppModel(settings).check,
        cmd=cmd,
        cwd=exe.parent if exe else None,
        hint=hint,
    )


def services(settings: Settings) -> list[Service]:
    """What a real run needs, and how to start each one."""
    from .models.flash_api import get_flash_model

    from .models import acestep_cpp

    out: list[Service] = []

    engine = (settings.acestep_engine or "auto").strip().lower()
    if engine == "cpp" or (engine == "auto" and acestep_cpp.cpp_ready(settings)):
        out.append(_acestep_cpp_service(settings))
    else:
        out.append(_acestep_python_service(settings))

    if settings.llm_provider == "ollama":
        ollama = shutil.which("ollama")
        out.append(
            Service(
                "Ollama",
                f"language model for the planner at {settings.llm_url} (optional: the planner falls back to its rule-based score)",
                _http_ok(settings.llm_url.rstrip("/") + "/api/tags"),
                cmd=[ollama, "serve"] if ollama else None,
                required=False,
                hint="" if ollama else "Ollama isn't installed (ollama.com). Runs still work, with the rule-based score.",
            )
        )

    flash = get_flash_model(settings)
    if getattr(flash, "ENGINE", "") == "cpp":
        out.append(Service("ACE Music Flash", "acemusic.cpp: runs inside each render, nothing to start now", flash.check))
    elif getattr(flash, "ENGINE", "") == "builtin":
        out.append(Service("ACE Music Flash", "built-in engine: starts inside each render, nothing to start now", lambda: {"ok": True}))
    elif getattr(flash, "ENGINE", "") == "service":
        acemusic = shutil.which("acemusic")
        out.append(
            Service(
                "ACE Music Flash",
                f"Flash service at {settings.flash_url}",
                flash.check,
                cmd=[acemusic, "service", "start"] if acemusic else None,
                detached=True,
                hint=""
                if acemusic
                else "Set up the built-in Flash engine (`faw flash setup`, then `faw flash download --accept-licence`), or start the ACE Music app.",
            )
        )
    return out


def _launch(svc: Service, settings: Settings) -> int | None:
    """Start one service; returns its process id (None for one that detaches itself)."""
    env = dict(os.environ, **svc.env)
    if svc.detached:
        subprocess.run(svc.cmd, cwd=svc.cwd, env=env, timeout=120)
        return None
    if os.name == "nt":
        # A window of its own, so its progress shows and closing the window stops it.
        p = subprocess.Popen(svc.cmd, cwd=svc.cwd, env=env, creationflags=NEW_CONSOLE)
    else:
        log = settings.data_dir / "run" / f"{svc.name.lower().replace(' ', '-')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab") as fh:
            p = subprocess.Popen(svc.cmd, cwd=svc.cwd, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        print(f"    Its output goes to {log}")
    return p.pid


def start(settings: Settings, *, wait_s: float = 900, dry_run: bool = False, poll_s: float = 3.0, out: Callable[[str], None] = print) -> int:
    """Start whatever isn't running yet and wait until it answers. 0 when everything
    required is up."""
    if settings.backend != "real":
        out("FAW_BACKEND isn't 'real', so runs use the test synthesiser and need nothing started.")
        out('To use the real models: faw settings set BACKEND real')
        return 0
    state = _read_state(settings)
    waiting: list[Service] = []
    problems = 0
    for svc in services(settings):
        res = svc.check()
        if res.get("ok"):
            out(f"[ok]      {svc.name}: {svc.why}")
            continue
        if svc.cmd is None:
            tag = "[missing]" if svc.required else "[skipped]"
            out(f"{tag} {svc.name}: not running. {svc.hint}")
            problems += svc.required
            continue
        out(f"[start]   {svc.name}: {' '.join(svc.cmd)}" + (f"  (in {svc.cwd})" if svc.cwd else ""))
        if dry_run:
            continue
        try:
            pid = _launch(svc, settings)
        except (OSError, subprocess.SubprocessError) as e:
            out(f"[failed]  {svc.name}: couldn't start it: {e}")
            problems += svc.required
            continue
        if pid:
            state[svc.name] = {"pid": pid, "started": time.time()}
        waiting.append(svc)
    if not dry_run:
        _write_state(settings, state)
    if waiting and not dry_run:
        out(f"Waiting for {', '.join(s.name for s in waiting)} to answer (the first start can take minutes while models download)...")
        deadline = time.monotonic() + wait_s
        next_note = time.monotonic() + 30
        while waiting and time.monotonic() < deadline:
            time.sleep(poll_s)
            for svc in list(waiting):
                if svc.check().get("ok"):
                    out(f"[ok]      {svc.name} is up")
                    waiting.remove(svc)
            if waiting and time.monotonic() >= next_note:
                out(f"          still waiting for {', '.join(s.name for s in waiting)}...")
                next_note = time.monotonic() + 30
        for svc in waiting:
            out(f"[failed]  {svc.name} didn't answer within {wait_s:.0f} s. Look at its window or log for the reason.")
            problems += svc.required
    if problems:
        out("Not everything a run needs is running; see above.")
        return 1
    out("Ready.")
    return 0


def stop(settings: Settings, *, out: Callable[[str], None] = print) -> int:
    """Stop the programs `faw start` started (and nothing else)."""
    state = _read_state(settings)
    if not state:
        out("Nothing started by `faw start` is recorded, so there is nothing to stop.")
        return 0
    for name, info in state.items():
        pid = int(info.get("pid", 0))
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=30)
            else:
                os.killpg(pid, signal.SIGTERM)
            out(f"Stopped {name} (process {pid}).")
        except (OSError, subprocess.SubprocessError) as e:
            out(f"{name} (process {pid}) was already gone or couldn't be stopped: {e}")
    _write_state(settings, {})
    return 0


def status(settings: Settings, *, out: Callable[[str], None] = print) -> int:
    ok = True
    for svc in services(settings):
        up = bool(svc.check().get("ok"))
        ok = ok and (up or not svc.required)
        out(f"{'[ok]     ' if up else '[down]   '} {svc.name}: {svc.why}" + ("" if up or not svc.hint else f". {svc.hint}"))
    return 0 if ok else 1


def run_after_start(settings: Settings, argv: list[str], main: Callable[[list[str]], int], *, wait_s: float = 900) -> int:
    """`faw run <command>`: start what's needed, then run the faw command."""
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        print("Give the command to run after starting, for example: faw run m1c --reuse <run folder>")
        return 2
    code = start(settings, wait_s=wait_s)
    if code != 0:
        return code
    print(f"\n> faw {' '.join(argv)}\n", flush=True)
    return main(argv)


def set_setting(key: str, value: str, path: Path | None = None) -> Path:
    """Write KEY=VALUE into the settings file (the repository's faw.env by default)."""
    from .config import REPO_ROOT, SETTINGS_FILE

    path = path or (Path(os.environ["FAW_SETTINGS_FILE"]) if os.environ.get("FAW_SETTINGS_FILE") else REPO_ROOT / SETTINGS_FILE)
    key = key.upper()
    key = key[4:] if key.startswith("FAW_") else key
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.is_file() else []
    new = f"{key}={value}"
    for i, line in enumerate(lines):
        k = line.split("=", 1)[0].strip().upper()
        if "=" in line and not line.lstrip().startswith("#") and k in (key, f"FAW_{key}"):
            lines[i] = new
            break
    else:
        lines.append(new)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

