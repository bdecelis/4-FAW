"""The built-in Flash engine: engine choice, the runner adapter, setup commands and the runner."""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from faw import flash_runner, flash_setup
from faw.cli import main as cli_main
from faw.config import Settings
from faw.models.flash_api import FlashError, FlashModel, MockFlash, get_flash_model
from faw.models.flash_local import LocalFlash, builtin_ready, find_builtin, run_runner

FAKE_RUNNER = r'''
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true")
ap.add_argument("--request")
ap.add_argument("--out")
ap.add_argument("--quiet", action="store_true")
ap.add_argument("--models")
ap.add_argument("--backend")
ap.add_argument("--lm-backend")
ap.add_argument("--staged", action="store_true")
a = ap.parse_args()
if a.check:
    print(json.dumps({"ok": True, "torch": "2.14.0", "cuda": True, "missing_models": []}))
    sys.exit(0)
req = json.loads(Path(a.request).read_text(encoding="utf-8"))
if req["caption"] == "sleep":
    time.sleep(60)
if req["caption"] == "fail":
    print("worker crashed", file=sys.stderr)
    print(json.dumps({"ok": False, "status": "failed", "error": "model worker exited: 1"}))
    sys.exit(1)
if req["caption"] == "silent":
    sys.exit(3)
d = Path(a.out) / "sess1"
d.mkdir(parents=True, exist_ok=True)
(d / "seen.json").write_text(json.dumps({"req": req, "args": sys.argv[1:]}), encoding="utf-8")
sf.write(str(d / "music.wav"), np.full((48000, 2), 0.25, np.float32), 48000)
print("some log line")
print(json.dumps({"ok": True, "wav": str(d / "music.wav"), "session": str(d), "seed": 77}))
'''


def _settings(tmp_path: Path, **kw) -> Settings:
    base = dict(data_dir=tmp_path, backend="real", flash_home=tmp_path / "flash", flash_python=sys.executable)
    base.update(kw)
    return Settings(**base)


def _models(path: Path) -> Path:
    for f in ("lm", "dit", "decoder"):
        (path / f).mkdir(parents=True, exist_ok=True)
        (path / f / "config.json").write_text("{}")
    return path


@pytest.fixture
def fake_runner(tmp_path):
    p = tmp_path / "fake_runner.py"
    p.write_text(FAKE_RUNNER)
    return p


# -- engine choice ---------------------------------------------------------------------

def test_engine_choice(tmp_path):
    assert isinstance(get_flash_model(Settings(data_dir=tmp_path, backend="mock")), MockFlash)
    # auto without setup: the service
    s = _settings(tmp_path, flash_python=str(tmp_path / "nope" / "python"))
    assert not builtin_ready(s)
    assert isinstance(get_flash_model(s), FlashModel)
    # auto once the environment and the three model folders exist: built in
    s = _settings(tmp_path, flash_models=str(_models(tmp_path / "m")))
    assert builtin_ready(s)
    assert isinstance(get_flash_model(s), LocalFlash)
    assert isinstance(get_flash_model(_settings(tmp_path, flash_engine="service", flash_models=str(tmp_path / "m"))), FlashModel)
    assert isinstance(get_flash_model(_settings(tmp_path, flash_engine="builtin")), LocalFlash)
    with pytest.raises(ValueError):
        get_flash_model(_settings(tmp_path, flash_engine="comfy"))


def _ready_home(home: Path) -> Path:
    py = home / "venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("")
    _models(home / "models")
    return home


def test_find_builtin_looks_beside_the_code(tmp_path, monkeypatch):
    # The engine was set up from another folder than the one faw runs from.
    monkeypatch.delenv("FAW_FLASH_HOME", raising=False)
    s = Settings(data_dir=tmp_path / "here", backend="real", flash_home=tmp_path / "here" / "flash")
    other = _ready_home(tmp_path / "backend" / "data" / "flash")
    found = find_builtin(s, places=[tmp_path / "nowhere", other])
    assert found is not None and found.flash_home == other.resolve()
    assert builtin_ready(found)
    # A ready engine at the default place wins, and nothing is found when none is ready.
    assert find_builtin(s, places=[tmp_path / "nowhere"]) is None
    _ready_home(s.flash_home)
    assert find_builtin(s, places=[other]) is s
    # An explicit FAW_FLASH_HOME is never second-guessed.
    monkeypatch.setenv("FAW_FLASH_HOME", str(tmp_path / "set"))
    assert find_builtin(Settings(data_dir=tmp_path, backend="real", flash_home=tmp_path / "set"), places=[other]) is None


def test_service_refused_says_how_to_fix(tmp_path):
    import httpx

    from faw.project_store import Grid

    def refuse(request):
        raise httpx.ConnectError("[WinError 10061] No connection could be made", request=request)

    s = Settings(data_dir=tmp_path, backend="real", flash_home=tmp_path / "flash", flash_url="http://127.0.0.1:23765")
    m = FlashModel(s, client=httpx.Client(base_url=s.flash_url, transport=httpx.MockTransport(refuse)))
    with pytest.raises(FlashError) as e:
        m.render(abc="X:1", caption="c", lyrics="", grid=Grid(bpm=120, beats_per_bar=4, bars=1, sample_rate=48000, key="C major"))
    msg = str(e.value)
    assert "faw flash setup" in msg and "FAW_FLASH_HOME" in msg and str(s.flash_home) in msg
    assert not m.check()["ok"] and "faw flash setup" in m.check()["detail"]


def test_m1c_stops_early_when_flash_is_unreachable(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAW_BACKEND", "real")
    monkeypatch.setenv("FAW_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FAW_FLASH_HOME", str(tmp_path / "flash"))
    monkeypatch.setenv("FAW_FLASH_URL", "http://127.0.0.1:9")
    assert cli_main(["m1c"]) == 1
    out = capsys.readouterr().out
    assert "faw flash setup" in out and "Traceback" not in out
    assert not (tmp_path / "experiments").exists() or not any((tmp_path / "experiments").iterdir())


def test_default_paths(tmp_path):
    s = Settings(data_dir=tmp_path, flash_home=tmp_path / "flash")
    assert s.flash_models_path() == tmp_path / "flash" / "models"
    assert "venv" in s.flash_python_path().parts


# -- the adapter -------------------------------------------------------------------------

def test_render_through_runner(tmp_path, fake_runner, grid):
    s = _settings(tmp_path)
    flash = LocalFlash(s, runner=fake_runner, keep_sessions=True)
    seen = []
    res = flash.render(abc="X:1\nK:Am\nA4|", caption="metal", lyrics="la", grid=grid, seed=9, progress=lambda f, m: seen.append(m))
    assert res.audio.shape == (grid.length, 2)
    assert np.allclose(res.audio[:1000], 0.25, atol=1e-3)
    assert res.seed == 77
    assert res.info["engine"] == "builtin"
    log = json.loads((s.flash_home / "sessions" / "sess1" / "seen.json").read_text())
    assert log["req"]["score"].startswith("X:1")
    assert log["req"]["bpm"] == 120 and log["req"]["keyscale"] == "A minor" and log["req"]["timesignature"] == "4"
    assert log["req"]["seed"] == 9
    assert "--lm-backend" in log["args"] and "transformers" in log["args"] and "--staged" in log["args"]
    assert seen[-1] == "Flash: done"


def test_render_cleans_up_session(tmp_path, fake_runner, grid):
    s = _settings(tmp_path)
    LocalFlash(s, runner=fake_runner).render(abc="X:1", caption="metal", lyrics="", grid=grid)
    assert not (s.flash_home / "sessions" / "sess1").exists()
    assert not list((s.flash_home / "sessions").glob("req-*"))


def test_render_failure_and_no_result(tmp_path, fake_runner, grid):
    flash = LocalFlash(_settings(tmp_path), runner=fake_runner)
    with pytest.raises(FlashError, match="worker exited"):
        flash.render(abc="X:1", caption="fail", lyrics="", grid=grid)
    with pytest.raises(FlashError, match="without a result"):
        flash.render(abc="X:1", caption="silent", lyrics="", grid=grid)


def test_timeout_stops_the_runner(tmp_path, fake_runner, grid):
    flash = LocalFlash(_settings(tmp_path, flash_timeout_s=1.0), runner=fake_runner)
    t = time.monotonic()
    with pytest.raises(FlashError, match="timed out"):
        flash.render(abc="X:1", caption="sleep", lyrics="", grid=grid)
    assert time.monotonic() - t < 20


def test_check(tmp_path, fake_runner):
    missing = LocalFlash(_settings(tmp_path, flash_python=str(tmp_path / "none")), runner=fake_runner).check()
    assert not missing["ok"] and "faw flash setup" in missing["detail"]
    ok = LocalFlash(_settings(tmp_path), runner=fake_runner).check()
    assert ok["ok"] and ok["engine"] == "builtin"


def test_run_runner_needs_python(tmp_path):
    with pytest.raises(FlashError, match="faw flash setup"):
        run_runner(tmp_path / "missing-python", ["--check"], timeout_s=5)


# -- setup ----------------------------------------------------------------------------------

def test_setup_plan_windows(tmp_path):
    s = Settings(data_dir=tmp_path, flash_home=tmp_path / "flash")
    steps = flash_setup.plan_setup(s, base_python=["py", "-3.13"], use_uv=False, platform="win32")
    cmds = [" ".join(st.cmd) for st in steps]
    assert cmds[0].startswith("py -3.13 -m venv")
    assert any("torch==2.14.0" in c and "whl/cu130" in c for c in cmds)
    assert any("acemusic @ https://github.com/ACE-Music/ACE-Music-V1-Flash/archive/refs/tags/v0.2.2.zip" in c for c in cmds)
    # The speed-ups are optional steps after Flash's code (Triton for Windows first).
    assert any("triton-windows==3.8.0.post29" in c for c in cmds) and any("flash-linear-attention" in c for c in cmds)


def test_setup_plan_linux_uv_and_cpu(tmp_path):
    s = Settings(data_dir=tmp_path, flash_home=tmp_path / "flash")
    steps = flash_setup.plan_setup(s, base_python=None, use_uv=True, platform="linux")
    assert steps[0].cmd[:2] == ["uv", "venv"]
    assert any(st.optional and "flash-linear-attention>=0.6,<0.7" in st.cmd for st in steps)
    cpu = flash_setup.plan_setup(s, base_python=["python3.12"], use_uv=False, cpu=True, platform="linux")
    assert any(flash_setup.CPU_TORCH_INDEX in st.cmd for st in cpu)
    with pytest.raises(RuntimeError):
        flash_setup.plan_setup(s, base_python=None, use_uv=False, platform="linux")


def test_run_steps_skips_failed_optional(capsys):
    steps = [
        flash_setup.Step("ok", [sys.executable, "-c", "pass"]),
        flash_setup.Step("optional", [sys.executable, "-c", "raise SystemExit(4)"], optional=True),
        flash_setup.Step("ok again", [sys.executable, "-c", "pass"]),
    ]
    assert flash_setup.run_steps(steps) == 0
    assert "Skipped" in capsys.readouterr().out
    assert flash_setup.run_steps([flash_setup.Step("bad", [sys.executable, "-c", "raise SystemExit(5)"])]) == 5


def test_show_quotes_specials():
    assert flash_setup.show(["pip", "install", "torch>=2.14", "a b"]) == 'pip install "torch>=2.14" "a b"'


def test_cli_flash_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAW_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FAW_FLASH_PYTHON", str(tmp_path / "none"))
    assert cli_main(["flash", "download"]) == 2  # no --accept-licence
    assert "Community License" in capsys.readouterr().out
    assert cli_main(["flash", "download", "--accept-licence", "--dry-run"]) == 0
    assert cli_main(["flash", "setup", "--dry-run", "--no-uv", "--python", sys.executable]) == (0 if sys.version_info >= (3, 12) else 2)
    assert cli_main(["flash", "check"]) == 1


# -- the runner, against stand-ins for acemusic -----------------------------------------

def _fake_acemusic(monkeypatch, status="complete"):
    calls: dict = {}

    def validate_options(values):
        calls["options"] = dict(values)
        return dict(values, redo=None)

    class Session:
        def __init__(self, root, options):
            self.directory = Path(root) / "s1"
            self.directory.mkdir(parents=True, exist_ok=True)
            self.options = dict(options, seed=options.get("seed") or 42)
            self.status = "created"
            self.events = []
            self.pcm = self.directory / "audio.f32"

    class Pipeline:
        def __init__(self, commands, logs, staged=False, quiet=False):
            calls["pipeline"] = {"commands": commands, "staged": staged, "quiet": quiet}

        def run(self, session):
            session.status = status
            if status != "complete":
                session.events.append({"event": "error", "message": "out of memory"})

        def close(self):
            calls["closed"] = True

    def write_wav(audio, path):
        Path(path).write_bytes(b"RIFF")
        return 1.0

    mods = {
        "acemusic": types.ModuleType("acemusic"),
        "acemusic.audio_output": types.SimpleNamespace(committed_pcm=lambda p: np.zeros((480, 2)), write_wav=write_wav),
        "acemusic.backend": types.SimpleNamespace(worker_commands=lambda a: {"lm": ["x"], "audio": ["y"]}),
        "acemusic.options": types.SimpleNamespace(validate_options=validate_options),
        "acemusic.pipeline": types.SimpleNamespace(Pipeline=Pipeline),
        "acemusic.session": types.SimpleNamespace(Session=Session),
        "acemusic.timeline": types.SimpleNamespace(SAMPLE_RATE=48000),
    }
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    return calls


def _req(tmp_path) -> Path:
    p = tmp_path / "req.json"
    p.write_text(json.dumps({"caption": "metal", "score": "X:1", "bpm": 110, "keyscale": "E minor", "timesignature": "4", "duration": 8.0}))
    return p


def test_runner_render(tmp_path, monkeypatch):
    calls = _fake_acemusic(monkeypatch)
    out = flash_runner.render(argparse.Namespace(request=_req(tmp_path), out=tmp_path / "o", staged=True, quiet=True))
    assert out["ok"] and out["seed"] == 42 and out["samples"] == 480
    o = calls["options"]
    assert o["score"] == "X:1" and o["abc"] is False and o["bpm"] == 110 and o["keyscale"] == "E minor" and o["streaming"] is False
    assert calls["pipeline"]["staged"] and calls["closed"]


def test_runner_render_failure(tmp_path, monkeypatch):
    calls = _fake_acemusic(monkeypatch, status="failed")
    out = flash_runner.render(argparse.Namespace(request=_req(tmp_path), out=tmp_path / "o", staged=False, quiet=True))
    assert not out["ok"] and out["error"] == "out of memory" and calls["closed"]


def test_runner_check_without_models(tmp_path, capsys):
    assert flash_runner.main(["--check", "--models", str(tmp_path)]) == 0
    res = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert res["missing_models"] == ["lm", "dit", "decoder"] and res["ok"] is False
