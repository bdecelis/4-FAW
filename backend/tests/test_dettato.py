"""dettato, the experimental render check: matching, the runner adapter and the report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from faw import dettato
from faw.cli import main as cli_main
from faw.config import Settings
from faw.dettato import DettatoError, DettatoTranscriber, compare, match
from faw.experiments_m1c import M1cOptions, M1cRunner
from faw.models.flash_api import MockFlash
from faw.models.mock import MockModel
from faw.planner import Planner
from faw.separate import get_separators

HEAVY = "110 bpm nu-metal with heavy drums, distorted bass, palm-muted guitars, synth pads and a male vocal"
LYRICS = "[verse]\nCity lights are fading\nI'm running out of time\n"


def test_match_counts_notes_by_time_and_pitch():
    ref = [(0.0, 60), (0.5, 62), (1.0, 64), (1.5, 65)]
    est = [(0.01, 60), (0.52, 62), (1.03, 76), (2.0, 67)]  # one an octave up, one extra
    m = match(ref, est)
    assert (m["matched"], m["written"], m["heard"]) == (2, 4, 4) and m["f1"] == 0.5
    assert m["median_offset_ms"] == 15.0
    assert match(ref, est, pitch="class")["matched"] == 3  # the octave counts as the same note name
    assert match(ref, est, pitch="any", tol_s=0.6)["matched"] == 4
    assert match(ref, [])["f1"] == 0.0 and match([], est)["f1"] == 0.0
    # Each heard note is used once, and the nearest one wins.
    assert match([(0.0, 60), (0.02, 60)], [(0.015, 60)])["matched"] == 1


def test_compare_pools_tracks_and_checks_drums():
    tracks = [
        {"name": "Piano", "is_drum": False, "notes": [[0.0, 0.4, 60, 90], [1.0, 1.4, 64, 90]]},
        {"name": "Saxophone", "is_drum": False, "notes": [[0.5, 0.9, 62, 90]]},  # wrongly grouped: still counts
        {"name": "Drums", "is_drum": True, "notes": [[0.0, 0.1, 36, 100], [0.5, 0.6, 38, 100]]},
    ]
    out = compare(tracks, [(0.0, 0.4, 60), (0.5, 0.9, 62), (1.0, 1.4, 64)], [0.0, 0.5, 1.0])
    assert out["notes"]["f1"] == 1.0
    assert out["drums"]["matched"] == 2 and out["drums"]["written"] == 3
    assert out["tracks_heard"] == ["Piano", "Saxophone", "Drums"]
    assert "drums" not in compare(tracks, [(0.0, 0.4, 60)], [])


FAKE_RUNNER = r'''
import json, sys
a = sys.argv[1:]
if "--check" in a:
    print(json.dumps({"ok": True, "dettato": "2.0.1", "torch": "2.14.0", "cuda": True}))
    sys.exit(0)
files = [x for x in a if x.endswith(".wav")]
tracks = [{"name": "Piano", "program": 0, "is_drum": False, "notes": [[0.0, 0.5, 60, 90]]},
          {"name": "Drums", "program": 0, "is_drum": True, "notes": [[0.0, 0.1, 36, 100]]}]
print("loading models")
print(json.dumps({"ok": True, "files": {f: {"tracks": tracks, "info": {}} for f in files}}))
'''


@pytest.fixture
def fake(tmp_path):
    r = tmp_path / "fake_dettato_runner.py"
    r.write_text(FAKE_RUNNER)
    return DettatoTranscriber(Path(sys.executable), None, runner=r, device="cpu")


def test_transcriber_runs_the_runner(fake, tmp_path):
    assert fake.check()["ok"]
    got = fake.transcribe([tmp_path / "a.wav", tmp_path / "b.wav"])
    assert set(got) == {str(tmp_path / "a.wav"), str(tmp_path / "b.wav")}
    assert got[str(tmp_path / "a.wav")]["tracks"][0]["name"] == "Piano"
    assert fake.transcribe([]) == {}


def test_the_real_runner_reports_what_is_missing(tmp_path):
    # This environment has no dettato: the runner says so instead of crashing.
    t = DettatoTranscriber(Path(sys.executable), tmp_path / "weights")
    res = t.check()
    assert res["ok"] is False and res.get("dettato") is None
    with pytest.raises(DettatoError, match="dettato failed"):
        t.transcribe([tmp_path / "a.wav"])
    assert not DettatoTranscriber(tmp_path / "nope", None).check()["ok"]


def test_setup_plan_pins_dettato(tmp_path):
    s = Settings(data_dir=tmp_path, dettato_home=tmp_path / "dettato")
    cmds = [" ".join(st.cmd) for st in dettato.plan_setup(s, base_python=["py"], use_uv=False, platform="win32")]
    assert any("dettato==2.0.1" in c for c in cmds) and any("torch==2.14.0" in c and "cu130" in c for c in cmds)
    assert dettato.download(s, dry_run=True) == 0


def test_m1c_render_check(store, registry, mock_settings, tmp_path, fake):
    runner = M1cRunner(store, MockModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp", separators=get_separators(mock_settings), transcriber=fake)
    report = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, mode="experimental", render_check=True))
    rc = report["render_check"]
    rows = rc["rows"]
    folders = {r["method"] for r in rows}
    assert {"guides", "flash_song", "guide_cover_70"} <= folders
    assert any(r["part"] == "whole song" and r["method"] == "flash_song" for r in rows)
    guide_parts = {r["part"] for r in rows if r["method"] == "guides"}
    assert {"drums", "bass", "vocals"} <= {p.lower() for p in guide_parts}
    drum_row = next(r for r in rows if r["method"] == "guides" and r["part"].lower() == "drums")
    assert "drums" in drum_row and "notes" not in drum_row
    out = tmp_path / "exp" / report["output_folder"].split("/")[-1]
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "## Render check (dettato, experimental)" in md and "guides/" in md
    assert json.loads((out / "results.json").read_text(encoding="utf-8"))["render_check"]["engine"] == "dettato"

    # Commercial projects skip it, and say why.
    report2 = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, methods=("flash_song",), compare_extract=False, render_check=True))
    assert "experimental" in report2["render_check"]["skipped"]
    # Without dettato set up, the report says how to set it up.
    runner.transcriber = None
    report3 = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, methods=("flash_song",), compare_extract=False, render_check=True, mode="experimental"))
    assert "faw dettato setup" in report3["render_check"]["skipped"]


def test_cli_render_check_needs_experimental(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAW_DATA_DIR", str(tmp_path))
    assert cli_main(["m1c", "--render-check"]) == 2
    assert "experimental" in capsys.readouterr().out
    monkeypatch.setenv("FAW_DETTATO_HOME", str(tmp_path / "dettato"))
    assert cli_main(["dettato", "check"]) == 1


def test_registry_keeps_dettato_experimental(registry):
    e = registry.get("dettato")
    assert e.tier == "unclear" and "Apache-2.0" in e.licence and "transcribe" in e.tasks
    assert not registry.allowed(e, "commercial") and registry.allowed(e, "experimental")
