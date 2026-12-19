"""The faster Flash runtime, DeFormer, the launcher (`faw start`) and faw.env settings."""

from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from faw import audio as au
from faw import config, deformer, flash_setup, launcher
from faw.cli import main as cli_main
from faw.config import Settings
from faw.deformer import DeformerSeparator, find_deformer
from faw.experiments_m1c import M1cOptions, M1cRunner
from faw.models import flash_local
from faw.models.flash_api import MockFlash
from faw.models.flash_local import LocalFlash, installed, lm_backend_for
from faw.models.mock import MockModel
from faw.planner import Planner
from faw.project_store import Grid
from faw.registry import LicenceError
from faw.separate import MockSeparator, get_separators, stems_for_track

HEAVY = "110 bpm nu-metal with heavy drums, distorted bass, palm-muted guitars, synth pads and a male vocal"
LYRICS = "[verse]\nCity lights are fading\nI'm running out of time\n"


# -- faw.env -----------------------------------------------------------------------------------------


def test_settings_file(tmp_path, monkeypatch):
    f = tmp_path / "faw.env"
    f.write_text('# a comment\nBACKEND=real\nFAW_ACESTEP_DIR="C:\\\\AI\\\\ACE-Step 1.5"\n\nflash_bits = 8\n', encoding="utf-8")
    monkeypatch.setenv("FAW_SETTINGS_FILE", str(f))
    monkeypatch.delenv("FAW_BACKEND", raising=False)
    monkeypatch.delenv("FAW_FLASH_BITS", raising=False)
    s = Settings()
    assert s.backend == "real" and s.acestep_dir == "C:\\\\AI\\\\ACE-Step 1.5" and s.flash_bits == "8"
    monkeypatch.setenv("FAW_BACKEND", "mock")  # the environment wins
    assert Settings().backend == "mock"
    launcher.set_setting("backend", "experimental-test", f)
    launcher.set_setting("FAW_DATA_DIR", "D:\\data", f)
    text = f.read_text(encoding="utf-8")
    assert "BACKEND=experimental-test" in text and "DATA_DIR=D:\\data" in text and "# a comment" in text
    assert config.read_settings_file(f)["FAW_FLASH_BITS"] == "8"
    assert cli_main(["settings", "set", "ACESTEP_CONFIG", "acestep-v15-base"]) == 0
    assert "ACESTEP_CONFIG=acestep-v15-base" in f.read_text(encoding="utf-8")


# -- the faster Flash runtime --------------------------------------------------------------------------


def _env_with(tmp_path: Path, *packages: str) -> Settings:
    venv = tmp_path / "flash" / "venv"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("")
    sp = venv / ("Lib/site-packages" if os.name == "nt" else "lib/python3.13/site-packages")
    for p in packages:
        (sp / p).mkdir(parents=True, exist_ok=True)
        (sp / p / "__init__.py").write_text("")
    return Settings(data_dir=tmp_path, backend="real", flash_home=tmp_path / "flash")


def test_lm_backend_picks_the_fastest_installed(tmp_path):
    s = _env_with(tmp_path / "a")
    assert lm_backend_for(s) == "transformers"
    s = _env_with(tmp_path / "b", "triton", "compressed_tensors")
    assert installed(s, "triton") and lm_backend_for(s) == "nanovllm"
    s = _env_with(tmp_path / "c", "triton", "compressed_tensors", "vllm")
    assert lm_backend_for(s) == "vllm"
    assert lm_backend_for(replace(s, flash_lm_backend="transformers")) == "transformers"
    args = LocalFlash(replace(s, flash_bits="8"))._model_args("nanovllm")
    assert args[args.index("--lm-backend") + 1] == "nanovllm" and args[args.index("--bits") + 1] == "8"
    assert "--bits" not in LocalFlash(replace(s, flash_bits="8"))._model_args("transformers")


FAKE_RUNNER = r'''
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
a = sys.argv
if "nanovllm" in a:
    print("triton kernel failed to compile", file=sys.stderr)
    print(json.dumps({"ok": False, "status": "failed", "error": "model worker exited: 1"}))
    sys.exit(1)
d = Path(a[a.index("--out") + 1]) / "s1"
d.mkdir(parents=True, exist_ok=True)
sf.write(str(d / "music.wav"), np.full((48000, 2), 0.1, np.float32), 48000)
print(json.dumps({"ok": True, "wav": str(d / "music.wav"), "session": str(d), "seed": 5, "lm": a[a.index("--lm-backend") + 1]}))
'''


def test_faster_runtime_falls_back_to_transformers(tmp_path, monkeypatch):
    runner = tmp_path / "runner.py"
    runner.write_text(FAKE_RUNNER)
    s = Settings(data_dir=tmp_path, backend="real", flash_home=tmp_path / "flash", flash_python=sys.executable)
    monkeypatch.setattr(flash_local, "lm_backend_for", lambda settings: "nanovllm")
    grid = Grid(bpm=120, beats_per_bar=4, bars=1, sample_rate=48000, key="C major")
    seen = []
    res = LocalFlash(s, runner=runner).render(abc="X:1", caption="c", lyrics="", grid=grid, progress=lambda f, m: seen.append(m))
    assert res.info["lm_backend"] == "transformers" and "nanovllm failed" in res.info["lm_fallback"]
    assert any("trying again with Transformers" in m for m in seen)
    # Chosen explicitly, a failing runtime is not retried.
    s2 = replace(s, flash_lm_backend="nanovllm")
    monkeypatch.setattr(flash_local, "lm_backend_for", lambda settings: settings.flash_lm_backend)
    with pytest.raises(Exception, match="failed"):
        LocalFlash(s2, runner=runner).render(abc="X:1", caption="c", lyrics="", grid=grid)


def test_speedup_steps():
    s = Settings(data_dir=Path("/x"), flash_home=Path("/x/flash"))
    win = flash_setup.speedup_steps(s, platform="win32")
    cmds = [" ".join(st.cmd) for st in win]
    assert all(st.optional for st in win)
    assert any("triton-windows==3.8.0.post29" in c for c in cmds) and any("flash-linear-attention" in c for c in cmds)
    assert all("torch==2.14.0" in c for c in cmds)  # keeps the CUDA build that is there
    assert not any("vllm" in c for c in cmds)
    assert any("vllm-0.33.0-cp313" in c for c in (" ".join(st.cmd) for st in flash_setup.speedup_steps(s, platform="win32", vllm=True)))
    linux = flash_setup.speedup_steps(s, platform="linux")
    assert not any("triton" in " ".join(st.cmd) for st in linux)
    # A fresh setup includes them, except on the CPU.
    plan = flash_setup.plan_setup(s, base_python=["py"], use_uv=False, platform="win32")
    assert any("triton-windows" in " ".join(st.cmd) for st in plan)
    assert not any("triton" in " ".join(st.cmd) for st in flash_setup.plan_setup(s, base_python=["py"], use_uv=False, platform="win32", cpu=True))
    assert cli_main(["flash", "speedup", "--dry-run"]) == 0


# -- DeFormer --------------------------------------------------------------------------------------------


FAKE_DEFORMER = """
import sys
from pathlib import Path
import soundfile as sf
a = sys.argv
assert a[1:3] == ["-m", "deformer.cli"], a
src, out = Path(a[a.index("--ckpt") + 2]), Path(a[a.index("-o") + 1])
x, sr = sf.read(str(src), always_2d=True)
assert sr == 44100
for i, name in enumerate(["drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind", "pitched_perc", "keys", "sitar", "sfx", "strings"]):
    (out / src.stem).mkdir(parents=True, exist_ok=True)
    sf.write(str(out / src.stem / (name + ".wav")), x * (0.05 + 0.01 * i), sr)
"""


def _fake_deformer(tmp_path: Path) -> DeformerSeparator:
    py = tmp_path / "python"
    py.write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAKE_DEFORMER))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    ckpt = tmp_path / "deformer_m.pt"
    ckpt.write_bytes(b"x")
    return DeformerSeparator(py, ckpt)


@pytest.mark.skipif(os.name == "nt", reason="the fake program is a script with a #! line")
def test_deformer_separator_runs_its_program(tmp_path):
    sep = _fake_deformer(tmp_path)
    assert sep.check()["ok"] and "--ckpt" in sep.command(Path("a.wav"), Path("o"))
    x = au.to_stereo((0.3 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000)).astype(np.float32))
    stems = sep.separate(x, 48000)
    assert len(stems) == 12 and all(len(v) == len(x) for v in stems.values())
    assert stems_for_track(stems, "guitar") == ["e_guitar", "ac_guitar"]
    assert stems_for_track(stems, "synth") == ["keys"] and stems_for_track(stems, "vocals") == ["vocals"]
    assert stems_for_track(stems, "backing_vocals") == ["vocals"]
    assert not DeformerSeparator(tmp_path / "nope", tmp_path / "x.pt").check()["ok"]


def test_deformer_setup_plan_and_licence(tmp_path, registry, capsys):
    s = Settings(data_dir=tmp_path, deformer_home=tmp_path / "deformer")
    steps = deformer.plan_setup(s, base_python=["py"], use_uv=False, platform="win32")
    cmds = [" ".join(st.cmd) for st in steps]
    assert any("torch==2.14.0 torchaudio" in c and "cu130" in c for c in cmds)
    assert any(deformer.DEFORMER_COMMIT in c for c in cmds)
    assert deformer.download(s, accept_licence=False) == 2
    assert "CC BY-NC 4.0" in capsys.readouterr().out
    assert registry.get("deformer").tier == "non_commercial"
    with pytest.raises(LicenceError):
        registry.check("deformer", "commercial", "separate")
    registry.check("deformer", "experimental", "separate")
    # m1c refuses DeFormer outside experimental projects.
    assert cli_main(["m1c", "--stem-separator", "deformer"]) == 2
    assert "experimental" in capsys.readouterr().out


@pytest.mark.skipif(os.name == "nt", reason="the fake program is a script with a #! line")
def test_find_and_choose_deformer(tmp_path, monkeypatch):
    monkeypatch.delenv("FAW_DEFORMER_HOME", raising=False)
    home = tmp_path / "elsewhere" / "deformer"
    py = home / "venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("")
    (home / "checkpoints").mkdir()
    (home / "checkpoints" / "deformer_m.pt").write_bytes(b"x")
    s = Settings(data_dir=tmp_path, backend="real", deformer_home=tmp_path / "deformer", stem_separator_family="deformer")
    assert find_deformer(s, places=[home]).deformer_home == home.resolve()
    assert get_separators(s)["stems"] is None or isinstance(get_separators(s)["stems"], DeformerSeparator)
    s_ready = replace(s, deformer_home=home)
    assert isinstance(get_separators(s_ready)["stems"], DeformerSeparator)


@pytest.mark.skipif(os.name == "nt", reason="the fake program is a script with a #! line")
def test_m1c_with_deformer_marks_the_stems_non_commercial(store, registry, mock_settings, tmp_path):
    seps = {"vocals": MockSeparator(), "stems": _fake_deformer(tmp_path), "why": {}}
    runner = M1cRunner(store, MockModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp", separators=seps)
    report = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, methods=("flash_song",), compare_extract=False, mode="experimental"))
    fs = report["methods"]["flash_song"]
    assert any("non-commercial" in n for n in fs["notes"])
    cut = {k: v.get("cut_by", "") for k, v in fs["stems"].items()}
    assert any("e_guitar+ac_guitar" in c for c in cut.values()) and any("DeFormer (drums)" == c for c in cut.values())
    # In a commercial project the registry keeps DeFormer out and ACE-Step cuts the instruments.
    report2 = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, methods=("flash_song",), compare_extract=False))
    notes2 = report2["methods"]["flash_song"]["notes"]
    assert any("stem separator wasn't used" in n and "non-commercial" in n for n in notes2)


# -- the launcher ----------------------------------------------------------------------------------------


def test_start_starts_waits_and_stop_stops(tmp_path, monkeypatch):
    flag = tmp_path / "up"
    cmd = [sys.executable, "-c", f"import pathlib, time; pathlib.Path({str(flag)!r}).write_text('1'); time.sleep(60)"]
    svc = launcher.Service("Fake", "a fake server", lambda: {"ok": flag.exists()}, cmd=cmd, cwd=tmp_path)
    optional = launcher.Service("Extra", "optional", lambda: {"ok": False}, required=False, hint="not installed")
    monkeypatch.setattr(launcher, "services", lambda settings: [svc, optional])
    s = Settings(data_dir=tmp_path, backend="real")
    lines: list[str] = []
    assert launcher.start(s, wait_s=20, poll_s=0.2, out=lines.append) == 0
    assert any("[start]" in x for x in lines) and any("Fake is up" in x for x in lines) and any("[skipped] Extra" in x for x in lines)
    pid = json.loads((tmp_path / "run" / "services.json").read_text())["Fake"]["pid"]
    # A second start leaves the running one alone.
    lines.clear()
    assert launcher.start(s, wait_s=5, poll_s=0.2, out=lines.append) == 0 and any("[ok]      Fake" in x for x in lines)
    assert launcher.stop(s, out=lines.append) == 0
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except OSError:
            break
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        time.sleep(0.1)
    else:
        pytest.fail("the started process is still running")


def test_start_reports_what_it_cannot_start(tmp_path, monkeypatch):
    missing = launcher.Service("ACE-Step", "music model", lambda: {"ok": False}, hint="Set the ACE-Step folder once")
    monkeypatch.setattr(launcher, "services", lambda settings: [missing])
    lines: list[str] = []
    assert launcher.start(Settings(data_dir=tmp_path, backend="real"), out=lines.append) == 1
    assert any("[missing] ACE-Step" in x and "Set the ACE-Step folder" in x for x in lines)
    assert launcher.start(Settings(data_dir=tmp_path, backend="mock"), out=lines.append) == 0  # nothing to start


def test_acestep_service_is_started_in_its_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher.shutil, "which", lambda name: f"/bin/{name}")
    s = Settings(data_dir=tmp_path, backend="real", acestep_dir=str(tmp_path), acestep_url="http://127.0.0.1:9", flash_engine="builtin")
    svcs = {x.name: x for x in launcher.services(s)}
    ace = svcs["ACE-Step"]
    assert ace.cmd == ["uv", "run", "acestep-api"] and ace.cwd == tmp_path and ace.env["ACESTEP_CONFIG_PATH"] == "acestep-v15-base"
    assert svcs["ACE Music Flash"].check()["ok"]  # the built-in engine needs nothing started
    no_dir = {x.name: x for x in launcher.services(replace(s, acestep_dir=""))}["ACE-Step"]
    assert no_dir.cmd is None and "faw settings set ACESTEP_DIR" in no_dir.hint


def test_run_starts_then_runs_the_command(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(launcher, "start", lambda settings, wait_s=900: calls.append("start") or 0)
    assert launcher.run_after_start(Settings(data_dir=tmp_path), ["--", "m1c", "--seed", "2"], lambda argv: calls.append(argv) or 0) == 0
    assert calls == ["start", ["m1c", "--seed", "2"]]
    assert launcher.run_after_start(Settings(data_dir=tmp_path), [], lambda argv: 0) == 2
