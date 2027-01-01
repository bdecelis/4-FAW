"""GroovaMusic: the generator wrapper, its run script, setup commands, the registry gate and the flow step."""

import json
import os
import stat
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from faw import audio as au
from faw import groova
from faw.cli import main as cli_main
from faw.config import Settings
from faw.flow import check_flow, preset
from faw.flow_runner import FlowRunner
from faw.groova import GroovaError, GroovaGenerator, find_groova, groova_lyrics
from faw.registry import LicenceError, Registry

# Stands in for GroovaMusic's environment: runs 4-FAW's groova_run.py with a fake `groova`
# package whose GroovaMusic/Msvae match the upstream names and the generate() keywords
# of model/groova.py at the pinned commit.
FAKE_GROOVA = '''
import json, os, numpy as np

class _Tok:
    def decode(self, ids):
        return "X:1\\nK:C\\n" + " ".join(str(i) for i in ids)

class _Model:
    text_tokenizer = _Tok()
    def generate(self, *, target_lyrics, natural_prompt, cot, seed, max_len, inference_timesteps, cfg_value):
        if os.environ.get("FAKE_OOM"):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        with open(os.environ["FAKE_LOG"], "w", encoding="utf-8") as f:
            json.dump({"lyrics": target_lyrics, "style": natural_prompt, "cot": cot, "seed": seed, "max_len": max_len, "steps": inference_timesteps, "cfg": cfg_value}, f)
        import torch
        n = 48000
        t = torch.arange(n) / 48000.0
        return torch.stack([0.5 * torch.sin(2 * 3.14159 * 220 * t)] * 2)

class GroovaMusic:
    def __init__(self, model_dir, *, device="cuda", backend=None):
        assert (model_dir / "groova" / "config.json").is_file()
        self.model = _Model()
    @property
    def last_abc_tokens(self):
        return [1, 2, 3]

class Msvae:
    sample_rate = 48000
    channels = 2
    def __init__(self, pcm, index=0, final=True):
        self.pcm = pcm
    @property
    def duration(self):
        return len(self.pcm) / (2 * self.channels * self.sample_rate)
    @staticmethod
    def encode(tensor, *, normalize):
        x = tensor.numpy().T
        if normalize:
            x = x / np.abs(x).max()
        return (x * 32767).astype("<i2").tobytes()
    def save(self, path):
        import wave
        with wave.open(str(path), "wb") as w:
            w.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
            w.writeframes(self.pcm)
'''

# A `torch` with the little groova_run.py and the fake use, so the test needs no PyTorch.
FAKE_TORCH = '''
import numpy as _np

class _T:
    def __init__(self, a):
        self.a = _np.asarray(a, dtype=_np.float32)
    def __truediv__(self, o):
        return _T(self.a / o)
    def __rmul__(self, o):
        return _T(self.a * o)
    def numpy(self):
        return self.a

def arange(n):
    return _T(_np.arange(n))

def sin(x):
    return _T(_np.sin(x.a))

def stack(xs):
    return _T(_np.stack([x.a for x in xs]))

def compile(model=None, **k):
    raise AssertionError("compile should be switched off without Triton")

class cuda:
    @staticmethod
    def is_available():
        return False
'''


def _home(tmp_path: Path, weights: bool = True) -> Settings:
    s = Settings(data_dir=tmp_path, backend="real", groova_home=tmp_path / "groova")
    code = groova.code_dir(s) / "groova"
    code.mkdir(parents=True)
    (code / "__init__.py").write_text(textwrap.dedent(FAKE_GROOVA))
    site = tmp_path / "site"
    site.mkdir()
    (site / "torch.py").write_text(textwrap.dedent(FAKE_TORCH))
    # The environment's Python: this Python, with the fake torch on its path (-I ignores
    # PYTHONPATH, so a wrapper puts it there).
    py = groova.venv_python(s)
    py.parent.mkdir(parents=True)
    py.write_text(f"#!/bin/sh\nexec {sys.executable} -c 'import sys; sys.path.insert(0, \"{site}\"); sys.argv = sys.argv[2:]; import runpy; runpy.run_path(sys.argv[0], run_name=\"__main__\")' \"$@\"\n")
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    if weights:
        for f in groova.WEIGHT_FILES:
            p = groova.weights_root(s) / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}")
    return s


pytestmark_posix = pytest.mark.skipif(os.name == "nt", reason="the fake Python is a shell script")

LYRICS = "[Verse 1]\nLine one\nLine two\n[Chorus]\nSing it\n[Verse 2]\nLine three"


def test_lyrics_use_groovamusics_tags():
    out = groova_lyrics(LYRICS)
    assert out == "[verse]\nLine one\nLine two\n\n[chorus]\nSing it\n\n[verse]\nLine three"
    assert groova_lyrics("[Pre-Chorus]\nx") == "[pre-chorus]\nx"
    assert groova_lyrics("  \n") == ""


@pytestmark_posix
def test_generator_runs_the_script_in_its_environment(tmp_path, monkeypatch):
    s = _home(tmp_path)
    log = tmp_path / "log.json"
    monkeypatch.setenv("FAKE_LOG", str(log))
    gen = GroovaGenerator.from_settings(s)
    assert gen.check()["ok"]
    cmd = gen.command(Path("job.json"), Path("out.wav"))
    assert cmd[1] == "-I" and cmd[2].endswith("groova_run.py") and cmd[cmd.index("--compile") + 1] == "auto"
    res = gen.generate("Dark synthwave, female vocal", LYRICS, seed=7, max_seconds=60, cot=True, steps=30, cfg=2.0)
    assert res.audio.shape == (48000, 2) and abs(float(np.abs(res.audio).max()) - 1.0) < 0.01
    sent = json.loads(log.read_text(encoding="utf-8"))
    assert sent["lyrics"].startswith("[verse]\nLine one") and sent["style"] == "Dark synthwave, female vocal"
    # 60 s at 0.16 s a step.
    assert sent["seed"] == 7 and sent["max_len"] == 375 and sent["steps"] == 30 and sent["cfg"] == 2.0 and sent["cot"] is True
    assert res.info["compiled"] is False and res.info["duration"] == 1.0
    assert res.abc.startswith("X:1")


@pytestmark_posix
def test_missing_setup_weights_lyrics_and_out_of_memory(tmp_path, monkeypatch):
    none = GroovaGenerator(tmp_path / "nope", tmp_path / "c", tmp_path / "w")
    assert "faw groova setup" in none.check()["error"]
    s = _home(tmp_path, weights=False)
    assert "--accept-licence" in GroovaGenerator.from_settings(s).check()["error"]
    for f in groova.WEIGHT_FILES:
        p = groova.weights_root(s) / "checkpoint" / f  # the model card's checkpoint/ layout
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
    gen = GroovaGenerator.from_settings(s)
    assert gen.check()["ok"] and gen.model.name == "checkpoint"
    with pytest.raises(GroovaError, match="needs lyrics"):
        gen.generate("rock", "")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log.json"))
    monkeypatch.setenv("FAKE_OOM", "1")
    with pytest.raises(GroovaError, match="faw stop"):
        gen.generate("rock", LYRICS)


def test_setup_plan_download_and_licence(tmp_path, capsys):
    s = Settings(data_dir=tmp_path, groova_home=tmp_path / "groova")
    win = [" ".join(st.cmd) for st in groova.plan_setup(s, base_python=["py"], use_uv=False, platform="win32")]
    assert any("torch==2.9.1" in c and "cu128" in c for c in win)
    assert any(groova.GROOVA_COMMIT in c for c in win)
    assert any("triton-windows" in c for c in win) and not any("flash-attn" in c or "sglang" in c for c in win)
    optional = [st for st in groova.plan_setup(s, base_python=["py"], use_uv=False, platform="win32") if st.optional]
    assert [st.cmd[-1] for st in optional] == [groova.TRITON_WINDOWS]
    linux = [" ".join(st.cmd) for st in groova.plan_setup(s, base_python=None, use_uv=True, linux_extras=True, platform="linux")]
    assert linux[0].startswith("uv venv") and any("flash-attn" in c for c in linux)
    # No download without --accept-licence, and the licence terms are shown first.
    assert groova.download(s, accept_licence=False) == 2
    out = capsys.readouterr().out
    assert "academic research only" in out and "train" in out and groova.GROOVA_COMMIT in out
    assert groova.download(s, accept_licence=True, dry_run=True) == 0
    assert groova.HF_REPO in capsys.readouterr().out


def test_find_groova_beside_the_code(tmp_path, monkeypatch):
    monkeypatch.delenv("FAW_GROOVA_HOME", raising=False)
    s = Settings(data_dir=tmp_path, groova_home=tmp_path / "nowhere")
    home = tmp_path / "data" / "groova"
    py = groova.venv_python(Settings(data_dir=tmp_path, groova_home=home))
    py.parent.mkdir(parents=True)
    py.write_text("")
    found = find_groova(s, places=[tmp_path / "other", home])
    assert found is not None and found.groova_home == home.resolve()
    monkeypatch.setenv("FAW_GROOVA_HOME", str(tmp_path / "nowhere"))
    assert find_groova(s, places=[home]) is None


def test_registry_gate_is_experimental_only(registry: Registry):
    e = registry.get("groovamusic-producer")
    assert e.tier == "non_commercial" and "Academic Research" in e.licence and e.training_data == "Not stated"
    assert any("train" in c for c in e.conditions)
    with pytest.raises(LicenceError):
        registry.check("groovamusic-producer", "commercial", "text2music")
    assert registry.check("groovamusic-producer", "experimental", "text2music") is e


def test_preset_needs_an_experimental_project(registry):
    f = preset("groova-stem-fission")
    msgs = [p.message for p in check_flow(f, registry, "commercial")]
    assert len(msgs) == 1 and "GroovaMusic Producer is non-commercial" in msgs[0] and "experimental" in msgs[0]
    assert check_flow(f, registry, "experimental") == []
    no_lyrics = f.model_copy(deep=True)
    no_lyrics.edges = [e for e in no_lyrics.edges if e.target != "groova"]
    assert any("connect its Lyrics input" in p.message for p in check_flow(no_lyrics, registry, "experimental"))


def test_preset_runs_in_test_mode(tmp_path, mock_settings, registry):
    runner = FlowRunner(mock_settings, registry)
    res = runner.run(preset("groova-stem-fission"), "experimental")
    assert res["failed"] == [] and set(res["ran"]) == {"lyrics", "groova", "vocal", "dry", "mix"}
    notes = res["nodes"]["groova"]["notes"]
    assert any("non-commercial" in n for n in notes) and any("academic research" in n for n in notes)
    # A second run reuses everything.
    again = runner.run(preset("groova-stem-fission"), "experimental")
    assert again["ran"] == [] and len(again["reused"]) == 5


class _FakeGen:
    def __init__(self):
        self.calls = []

    def generate(self, style, lyrics, **kw):
        self.calls.append((style, lyrics, kw))
        return groova.GroovaResult(au.to_stereo(np.zeros(4800, np.float32)), {"peak_gpu_gb": 9.1, "compiled": True}, "X:1")


def test_step_passes_its_settings_and_reports_gpu_memory(tmp_path, registry):
    s = Settings(data_dir=tmp_path, backend="real")
    fake = _FakeGen()
    runner = FlowRunner(s, registry, model=object(), planner=object(), groova_factory=lambda: fake, separator_factory=lambda m, r: None)
    f = preset("groova-stem-fission")
    f.node("groova").options.update({"seed": 9, "max_seconds": 120, "cot": True, "style": "lo-fi"})
    f.nodes = [n for n in f.nodes if n.id in ("lyrics", "groova")]
    f.edges = [e for e in f.edges if e.target == "groova"]
    res = runner.run(f, "experimental")
    assert res["failed"] == [], res
    style, lyrics, kw = fake.calls[0]
    assert style == "lo-fi" and "[chorus]" in lyrics.lower() and kw == {"seed": 9, "max_seconds": 120.0, "cot": True, "steps": 40, "cfg": 1.5}
    assert any("9.1 GB" in n for n in res["nodes"]["groova"]["notes"])
    with pytest.raises(Exception, match="experimental"):
        runner.run(f, "commercial")


def test_reuse_wav_skips_the_model(tmp_path, registry):
    wav = tmp_path / "old.wav"
    au.write_wav(wav, au.to_stereo(np.zeros(4800, np.float32)), 48000)
    s = Settings(data_dir=tmp_path, backend="real")
    runner = FlowRunner(s, registry, model=object(), planner=object(), groova_factory=lambda: pytest.fail("no render expected"))
    f = preset("groova-stem-fission")
    f.node("groova").options["reuse_wav"] = str(wav)
    f.nodes = [n for n in f.nodes if n.id in ("lyrics", "groova")]
    f.edges = [e for e in f.edges if e.target == "groova"]
    res = runner.run(f, "experimental")
    assert res["failed"] == [] and any("Reused old.wav" in n for n in res["nodes"]["groova"]["notes"])


def test_cli_check_and_download_need_the_licence(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAW_GROOVA_HOME", str(tmp_path / "groova"))
    monkeypatch.setenv("FAW_DATA_DIR", str(tmp_path))
    assert cli_main(["groova", "check"]) == 1
    assert "faw groova setup" in capsys.readouterr().out
    assert cli_main(["groova", "download"]) == 2
    assert cli_main(["groova", "setup", "--dry-run", "--no-uv", "--python", sys.executable]) == 0
    out = capsys.readouterr().out
    assert "torch==2.9.1" in out and groova.GROOVA_COMMIT in out
