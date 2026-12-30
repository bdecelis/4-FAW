"""Stem Fission: the separator wrapper, its setup commands, the registry and the flow steps."""

import os
import stat
import sys
import textwrap
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from faw import audio as au
from faw import stemfission
from faw.cli import main as cli_main
from faw.config import Settings
from faw.flow import check_flow, preset
from faw.flow_runner import FlowRunner
from faw.registry import Registry
from faw.separate import SeparatorError, get_separators, stems_for_track
from faw.stemfission import StemFissionSeparator, find_stemfission

# Stands in for `python -m stem_fission.cli`, with the arguments of its cli.py at the pinned
# commit: songs, --model, --stems, --quality, --output-dir, --weights-dir, --device.
FAKE_CLI = """
import argparse, os, sys
from pathlib import Path
import soundfile as sf
assert sys.argv[1:3] == ["-m", "stem_fission.cli"], sys.argv
p = argparse.ArgumentParser()
p.add_argument("songs", nargs="+", type=Path)
p.add_argument("--model", choices=["v1-Large", "v1-Small", "dereverb-v1-Large"], default="v1-Large")
p.add_argument("--stems", nargs="+")
p.add_argument("--quality", choices=["medium", "high", "highest"])
p.add_argument("--output-dir", type=Path, default=Path("separated"))
p.add_argument("--weights-dir", type=Path)
p.add_argument("--device")
a = p.parse_args(sys.argv[3:])
if os.environ.get("FAKE_OOM"):
    print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", file=sys.stderr)
    sys.exit(1)
all_stems = ["vocals", "reverb"] if a.model.startswith("dereverb") else ["vocals", "drums", "bass", "other"]
for song in a.songs:
    x, sr = sf.read(str(song), always_2d=True)
    assert sr == 44100
    d = a.output_dir / song.stem
    d.mkdir(parents=True, exist_ok=True)
    for i, stem in enumerate(a.stems or all_stems):
        sf.write(str(d / (stem + ".wav")), x * (0.1 + 0.1 * i), sr, subtype="FLOAT")
        print(d / (stem + ".wav"))
"""

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake program is a script with a #! line")


def _home(tmp_path: Path, models=("v1-Large",)) -> Settings:
    s = Settings(data_dir=tmp_path, backend="real", stemfission_home=tmp_path / "sf")
    py = stemfission.python_path(s)
    py.parent.mkdir(parents=True)
    py.write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAKE_CLI))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    w = stemfission.weights_dir(s)
    w.mkdir(parents=True)
    for m in models:
        for f in stemfission.WEIGHTS[m]:
            (w / f).write_bytes(b"x")
    return s


def _tone(n=48000):
    return au.to_stereo((0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / 48000)).astype(np.float32))


def test_separator_runs_stem_fissions_program(tmp_path):
    s = _home(tmp_path)
    sep = StemFissionSeparator.from_settings(s)
    assert sep.check()["ok"] and sep.model_id == "stem-fission-v1-large"
    cmd = sep.command(Path("a.wav"), Path("o"))
    assert cmd[1:3] == ["-m", "stem_fission.cli"] and "--weights-dir" in cmd and "--quality" not in cmd
    x = _tone()
    stems = sep.separate(x, 48000)
    assert sorted(stems) == ["bass", "drums", "other", "vocals"]
    assert all(len(v) == len(x) for v in stems.values())
    # Parts without a stem of their own share "other", as with HTDemucs.
    assert stems_for_track(stems, "guitar") == ["other"] and stems_for_track(stems, "bass") == ["bass"]


def test_only_the_stems_asked_for_and_the_quality(tmp_path):
    s = _home(tmp_path)
    sep = StemFissionSeparator.from_settings(s, stems=("vocals",), quality="high")
    assert sep.command(Path("a.wav"), Path("o"))[-4:] == ["--quality", "high", "--stems", "vocals"]
    assert list(sep.separate(_tone(), 48000)) == ["vocals"]


def test_missing_setup_or_weights_and_out_of_memory(tmp_path, monkeypatch):
    s = _home(tmp_path)
    small = StemFissionSeparator.from_settings(s, "v1-Small")
    assert not small.check()["ok"] and "--model v1-Small" in small.check()["error"]
    none = StemFissionSeparator(tmp_path / "nope", tmp_path / "w")
    assert "faw stemfission setup" in none.check()["error"]
    monkeypatch.setenv("FAKE_OOM", "1")
    with pytest.raises(SeparatorError, match="v1-Small"):
        StemFissionSeparator.from_settings(s).separate(_tone(), 48000)


def test_setup_plan_download_and_licence(tmp_path, capsys):
    s = Settings(data_dir=tmp_path, stemfission_home=tmp_path / "sf")
    cmds = [" ".join(st.cmd) for st in stemfission.plan_setup(s, base_python=["py"], use_uv=False, platform="win32")]
    assert any("torch==2.14.0 torchaudio" in c and "cu130" in c for c in cmds)
    assert any(stemfission.STEMFISSION_COMMIT in c for c in cmds)
    assert stemfission.download(s, model="v1-Small", dry_run=True) == 0
    out = capsys.readouterr().out
    assert "MIT" in out and "stem-fission-v1-Small-separator-967e9642.pt" in out
    assert stemfission.download(s, model="nope") == 2


def test_registry_puts_it_in_the_open_tier(registry):
    for mid in ("stem-fission-v1-large", "stem-fission-v1-small"):
        e = registry.check(mid, "commercial", "separate")
        assert e.tier == "open" and "MIT" in e.licence and e.training_data == "Not stated"
    registry.check("stem-fission-dereverb", "commercial", "dereverb")


def test_find_stemfission_beside_the_code(tmp_path, monkeypatch):
    monkeypatch.delenv("FAW_STEMFISSION_HOME", raising=False)
    real = _home(tmp_path)
    elsewhere = replace(real, stemfission_home=tmp_path / "empty")
    assert find_stemfission(elsewhere, places=[real.stemfission_home]).stemfission_home == real.stemfission_home.resolve()


def test_m1c_settings_can_pick_stem_fission(tmp_path):
    s = replace(_home(tmp_path), stem_separator_family="stem-fission", vocal_separator_family="stem_fission")
    seps = get_separators(s)
    assert isinstance(seps["stems"], StemFissionSeparator) and isinstance(seps["vocals"], StemFissionSeparator)
    assert seps["vocals"].stems == ("vocals",)


def test_flow_preset_runs_with_stem_fission(tmp_path):
    s = _home(tmp_path, models=("v1-Large", "dereverb-v1-Large"))
    real = {}

    def factory(model_id, role):
        model = stemfission.MODEL_FOR_ID[model_id]
        sep = StemFissionSeparator.from_settings(s, model, stems={"vocals": ("vocals",), "stems": ("drums", "bass", "other"), "dereverb": None}[role])
        real.setdefault(role, sep)
        return sep

    runner = FlowRunner(replace(s, backend="mock"), Registry.load(), separator_factory=factory)
    f = preset("stem-fission")
    assert check_flow(f, runner.registry, "commercial") == []
    # Take the reverb off the vocal before the clean-up.
    f.nodes.append(f.nodes[0].model_copy(update={"id": "dry", "type": "dereverb_vocal", "model": "stem-fission-dereverb", "options": {}}))
    f.edges = [e for e in f.edges if not (e.target == "clean" and e.target_port == "vocal")]
    f.edges += [
        f.edges[0].model_copy(update={"id": "v-dry", "source": "vocal", "source_port": "vocal", "target": "dry", "target_port": "vocal"}),
        f.edges[0].model_copy(update={"id": "dry-clean", "source": "dry", "source_port": "vocal", "target": "clean", "target_port": "vocal"}),
    ]
    res = runner.run(f, "commercial")
    assert res["failed"] == [], {n: r.get("error") for n, r in res["nodes"].items()}
    assert set(real) == {"vocals", "stems", "dereverb"}
    carve = runner.cache.index(res["nodes"]["carve"]["key"])
    assert {x["name"] for x in carve["ports"]["stems"]["files"]} >= {"drums", "bass"}
    dry = runner.cache.index(res["nodes"]["dry"]["key"])
    assert set(dry["ports"]) == {"vocal", "reverb"}


def test_flow_step_says_what_to_set_up(tmp_path):
    s = Settings(data_dir=tmp_path, backend="real", stemfission_home=tmp_path / "none")
    runner = FlowRunner(s, Registry.load())
    with pytest.raises(Exception, match="faw stemfission setup"):
        runner._separator("stem-fission-v1-small", "stems")


def test_cli_check(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAW_STEMFISSION_HOME", str(tmp_path / "none"))
    assert cli_main(["stemfission", "check", "--model", "v1-Small"]) == 1
    assert "faw stemfission setup" in capsys.readouterr().out
