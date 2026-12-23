"""acemusic.cpp (Flash) and acestep.cpp (ACE-Step): adapters, fallbacks, launcher and downloads,
with stand-in programs and a stand-in server."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import sys

import httpx
import numpy as np
import pytest
import soundfile as sf

from faw import launcher, native
from faw.cli import main as cli_main
from faw.config import Settings
from faw.models import get_music_model
from faw.models.acestep_api import AceStepError, AceStepModel
from faw.models.acestep_cpp import AceStepCppModel, FallbackMusicModel, split_multipart
from faw.models.base import GenRequest, GenResult
from faw.models.flash_api import FlashError, get_flash_model
from faw.models.flash_cpp import AceMusicCppFlash, FallbackFlash, cpp_ready
from faw.project_store import Grid

GRID = Grid(bpm=120, beats_per_bar=4, bars=2, sample_rate=48000, key="E minor")

FAKE_GENERATE = r'''#!PYTHON
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

args = sys.argv[1:]
opts = {}
i = 1
while i < len(args):
    opts[args[i]] = args[i + 1]
    i += 2
if "--help" in args:
    print("usage: acemusic-generate CAPTION --out DIR")
    sys.exit(0)
out = Path(opts["--out"])
out.mkdir(parents=True, exist_ok=True)
record = {"caption": args[0], "opts": opts, "score": Path(opts["--score"]).read_text(), "lyrics": Path(opts["--lyrics"]).read_text() if "--lyrics" in opts else None}
Path(sys.argv[0]).with_name("last-call.json").write_text(json.dumps(record))
if "FAIL" in args[0]:
    (out / "driver-error.txt").write_text("the DiT stage ran out of memory")
    sys.exit(1)
sr = 48000
n = int(float(opts["--seconds"]) * sr) + 1000
sf.write(out / "output.wav", np.full((n, 2), 0.1, dtype=np.float32), sr)
'''


def make_acemusic(tmp_path):
    root = tmp_path / "acemusic"
    (root / "bin").mkdir(parents=True)
    exe = root / "bin" / ("acemusic-generate.exe" if os.name == "nt" else "acemusic-generate")
    exe.write_text(FAKE_GENERATE.replace("PYTHON", sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    models = root / "models"
    models.mkdir()
    for f in ("lm-int8.gguf", "dit.gguf", "decoder.gguf"):
        (models / f).write_bytes(b"gguf")
    return root


def settings(tmp_path, **kw):
    base = dict(data_dir=tmp_path / "data", backend="real", flash_home=tmp_path / "no-flash")
    base.update(kw)
    return Settings(**base)


class FakeBuiltin:
    ENGINE = "builtin"
    MODEL_ID = "ace-music-v1-flash"

    def __init__(self):
        self.calls = 0

    def render(self, **kw):
        self.calls += 1
        return GenResult(audio=np.zeros((kw["grid"].length, 2), np.float32), seed=1, model_id=self.MODEL_ID, settings={}, info={"engine": "builtin"})

    def check(self):
        return {"ok": True}

    def release(self):
        pass


@pytest.mark.skipif(os.name == "nt", reason="the stand-in program is a script with a #! line")
def test_acemusic_cpp_renders_from_score(tmp_path):
    root = make_acemusic(tmp_path)
    s = settings(tmp_path, acemusic_dir=str(root))
    assert cpp_ready(s)
    flash = AceMusicCppFlash(s, poll_s=0.01)
    assert flash.check()["ok"]
    seen = []
    res = flash.render(abc="X:1\nK:Em\nE4|", caption="dark synth pop", lyrics="[verse]\nhello", grid=GRID, seed=7, progress=lambda f, m: seen.append(m))
    assert res.audio.shape == (GRID.length, 2)
    assert res.info["engine"] == "cpp" and res.seed == 7
    call = json.loads((root / "bin" / "last-call.json").read_text())
    assert call["caption"] == "dark synth pop"
    assert call["score"].startswith("X:1") and call["lyrics"].startswith("[verse]")
    o = call["opts"]
    assert float(o["--seconds"]) == pytest.approx(GRID.duration_s)
    assert o["--bpm"] == "120" and o["--key"] == "E minor" and o["--meter"] == "4" and o["--seed"] == "7"
    assert o["--models"] == str(root / "models")
    assert seen[-1] == "Flash: done"


@pytest.mark.skipif(os.name == "nt", reason="the stand-in program is a script with a #! line")
def test_acemusic_cpp_failure_falls_back_to_builtin(tmp_path):
    root = make_acemusic(tmp_path)
    s = settings(tmp_path, acemusic_dir=str(root))
    with pytest.raises(FlashError, match="ran out of memory"):
        AceMusicCppFlash(s, poll_s=0.01).render(abc="X:1", caption="FAIL", lyrics="", grid=GRID)
    backup = FakeBuiltin()
    res = FallbackFlash(AceMusicCppFlash(s, poll_s=0.01), backup).render(abc="X:1", caption="FAIL", lyrics="", grid=GRID)
    assert backup.calls == 1 and "ran out of memory" in res.info["engine_fallback"]
    with pytest.raises(FlashError):
        FallbackFlash(AceMusicCppFlash(s, poll_s=0.01), None).render(abc="X:1", caption="FAIL", lyrics="", grid=GRID)


def test_flash_engine_choice(tmp_path):
    root = make_acemusic(tmp_path)
    assert isinstance(get_flash_model(settings(tmp_path, acemusic_dir=str(root))), FallbackFlash)
    assert isinstance(get_flash_model(settings(tmp_path, acemusic_dir=str(root), flash_engine="cpp")), AceMusicCppFlash)
    (root / "models" / "dit.gguf").unlink()
    chosen = get_flash_model(settings(tmp_path, acemusic_dir=str(root)))
    assert getattr(chosen, "ENGINE", "") == "service"  # no models, no built-in: the service
    with pytest.raises(ValueError):
        get_flash_model(settings(tmp_path, flash_engine="rust"))


# --- acestep.cpp ---------------------------------------------------------------------------


def wav_bytes(seconds=4.0, sr=48000):
    buf = io.BytesIO()
    sf.write(buf, np.full((int(seconds * sr), 2), 0.2, np.float32), sr, format="WAV")
    return buf.getvalue()


class FakeAceServer:
    """Speaks ace-server's job API: /lm, /synth, /job, /health, /props."""

    def __init__(self, fail_synth=False):
        self.jobs: dict[str, dict] = {}
        self.requests: list[tuple[str, object]] = []
        self.fail_synth = fail_synth
        self.polls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/props":
            return httpx.Response(200, json={"models": {"dit": ["acestep-v15-base-Q8_0", "acestep-v15-turbo-Q8_0"], "lm": ["acestep-5Hz-lm-4B-Q8_0"]}})
        if path in ("/lm", "/synth") and request.method == "POST":
            ctype = request.headers["content-type"]
            if ctype.startswith("multipart/"):
                parts = dict()
                for c, data in split_multipart(ctype, request.content):
                    parts[c] = data
                body = json.loads(parts["application/json"])
                body["_audio_bytes"] = len(parts["audio/wav"])
            else:
                body = json.loads(request.content)
            self.requests.append((path, body))
            job = str(len(self.jobs) + 1)
            self.jobs[job] = {"path": path, "body": body}
            return httpx.Response(200, json={"id": job})
        if path == "/job":
            job = self.jobs[request.url.params["id"]]
            if request.url.params.get("result"):
                if job["path"] == "/lm":
                    return httpx.Response(200, json=[{**job["body"], "audio_codes": "1,2,3"}])
                b = "ace-batch-boundary"
                content = (
                    f"--{b}\r\nContent-Type: audio/wav\r\n\r\n".encode() + wav_bytes()
                    + f"\r\n--{b}\r\nContent-Type: application/octet-stream\r\n\r\n".encode() + b"\0\0\0\0"
                    + f"\r\n--{b}--\r\n".encode()
                )
                return httpx.Response(200, content=content, headers={"content-type": f"multipart/mixed; boundary={b}"})
            self.polls += 1
            if self.fail_synth and job["path"] == "/synth":
                return httpx.Response(200, json={"status": "failed", "error": "out of VRAM"})
            if self.polls % 2:
                return httpx.Response(200, json={"status": "running", "progress": {"stage": "dit", "step": 3, "total": 50}})
            return httpx.Response(200, json={"status": "done"})
        return httpx.Response(404)


def ace_cpp(tmp_path, server, **kw):
    s = settings(tmp_path, **kw)
    return AceStepCppModel(s, client=httpx.Client(base_url=s.acestep_cpp_url, transport=httpx.MockTransport(server)), poll_s=0.0)


def test_acestep_cpp_text2music_runs_lm_then_synth(tmp_path):
    server = FakeAceServer()
    m = ace_cpp(tmp_path, server)
    assert m.check()["ok"]
    res = m.generate(GenRequest(task="text2music", caption="drums", grid=GRID, seed=5))
    assert [p for p, _ in server.requests] == ["/lm", "/synth"]
    lm, synth = server.requests[0][1], server.requests[1][1]
    assert lm["lyrics"] == "[Instrumental]" and lm["bpm"] == 120 and lm["keyscale"] == "E minor" and lm["timesignature"] == "4"
    assert synth["audio_codes"] == "1,2,3" and synth["synth_model"] == "acestep-v15-base-Q8_0" and synth["output_format"] == "wav24"
    assert res.audio.shape == (GRID.length, 2) and res.model_id == "acestep-1.5-base"


def test_acestep_cpp_extract_sends_audio_as_multipart(tmp_path):
    server = FakeAceServer()
    m = ace_cpp(tmp_path, server)
    src = np.zeros((GRID.length, 2), np.float32)
    m.generate(GenRequest(task="extract", caption="", grid=GRID, track="vocals", src_audio=src, lyrics="la la"))
    path, body = server.requests[0]
    assert path == "/synth" and body["task_type"] == "extract" and body["track"] == "vocals"
    assert body["inference_steps"] == 50 and body["guidance_scale"] == 1.0 and body["_audio_bytes"] > 1000
    assert body["vocal_language"] == "en" and body["lyrics"] == "la la"


def test_acestep_cpp_failure_and_python_fallback(tmp_path):
    server = FakeAceServer(fail_synth=True)
    m = ace_cpp(tmp_path, server)
    with pytest.raises(AceStepError, match="out of VRAM"):
        m.generate(GenRequest(task="text2music", caption="x", grid=GRID))

    class FakePython:
        def __init__(self, ok):
            self.ok = ok
            self.calls = 0

        def check(self):
            return {"ok": self.ok}

        def generate(self, req, progress=None):
            self.calls += 1
            return GenResult(audio=np.zeros((GRID.length, 2), np.float32), seed=1, model_id="acestep-1.5-base", settings={}, info={})

    py = FakePython(True)
    res = FallbackMusicModel(m, py).generate(GenRequest(task="text2music", caption="x", grid=GRID))
    assert py.calls == 1 and "out of VRAM" in res.info["engine_fallback"]
    with pytest.raises(AceStepError):
        FallbackMusicModel(m, FakePython(False)).generate(GenRequest(task="text2music", caption="x", grid=GRID))


def make_acestep(tmp_path):
    root = tmp_path / "acestep.cpp"
    (root / "models").mkdir(parents=True)
    (root / ("ace-server.exe" if os.name == "nt" else "ace-server")).write_text("")
    for f in native.acestep_files():
        (root / "models" / f).write_bytes(b"gguf")
    return root


def test_music_engine_choice_and_launcher(tmp_path):
    assert isinstance(get_music_model(settings(tmp_path)), AceStepModel)
    root = make_acestep(tmp_path)
    s = settings(tmp_path, acestep_cpp_dir=str(root))
    assert isinstance(get_music_model(s), FallbackMusicModel)
    assert isinstance(get_music_model(settings(tmp_path, acestep_cpp_dir=str(root), acestep_engine="python")), AceStepModel)
    ace = launcher.services(s)[0]
    assert ace.cmd[1:] == ["--models", str(root / "models"), "--host", "127.0.0.1", "--port", "8085"]
    assert ace.cwd == root
    (root / "models" / "acestep-v15-base-Q8_0.gguf").unlink()
    assert isinstance(get_music_model(s), AceStepModel)  # no base DiT: the Python server
    forced = launcher.services(settings(tmp_path, acestep_cpp_dir=str(root), acestep_engine="cpp"))[0]
    assert forced.cmd is None and "faw native models acestep" in forced.hint


def test_launcher_shows_acemusic_cpp(tmp_path):
    root = make_acemusic(tmp_path)
    names = {sv.name: sv.why for sv in launcher.services(settings(tmp_path, acemusic_dir=str(root)))}
    assert "acemusic.cpp" in names["ACE Music Flash"]


# --- downloads ------------------------------------------------------------------------------


def test_fetch_checks_and_resumes(tmp_path):
    data = b"x" * 5000
    good = hashlib.sha256(data).hexdigest()

    def handler(request):
        rng = request.headers.get("range")
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            return httpx.Response(206, content=data[start:])
        return httpx.Response(200, content=data)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dst = tmp_path / "m" / "dit.gguf"
    dst.parent.mkdir()
    dst.with_name("dit.gguf.part").write_bytes(data[:1000])
    native.fetch(client, "https://example.test/dit.gguf", dst, sha256=good, out=lambda m: None)
    assert dst.read_bytes() == data
    with pytest.raises(RuntimeError, match="checksum"):
        native.fetch(client, "https://example.test/other", tmp_path / "m" / "o.gguf", sha256="0" * 64, out=lambda m: None)


def test_acemusic_download_refuses_an_unpinned_manifest(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"abc  dit.gguf\n")))
    msgs = []
    assert native.download_acemusic(settings(tmp_path), client=client, out=msgs.append) == 1
    assert any("isn't the one acemusic.cpp pins" in m for m in msgs)
    assert not (tmp_path / "data" / "acemusic" / "models" / "dit.gguf").exists()


def test_cli_native(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAW_DATA_DIR", str(tmp_path / "data"))
    assert cli_main(["native", "check"]) == 1
    assert "acestep.cpp (ACE-Step)" in capsys.readouterr().out
    assert cli_main(["native", "models", "acemusic"]) == 1
    assert "--accept-licence" in capsys.readouterr().out
    assert cli_main(["native", "models", "both", "--dry-run"]) == 0
    assert "acestep-v15-base-Q8_0.gguf" in capsys.readouterr().out
