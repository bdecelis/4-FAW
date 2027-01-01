"""What 4-FAW takes from ACE Music 0.4.4: instrumental scores, a tempo change that keeps the
melody's pace, a style taken from a chosen passage of a song, the audio.cpp processor
fallback, waiting for the planner to leave the graphics card, and the engine's version."""

import json
import os
import stat
import sys
import textwrap

import httpx
import numpy as np
import pytest

from faw.arrange import Note, Part, arrange
from faw.config import Settings
from faw.flow import CATALOG, Flow, check_flow
from faw.flow_runner import FlowRunner
from faw.lyrics import INSTRUMENT_MELODY_VOICE, INSTRUMENTAL_LYRICS, apply_lyrics, flash_score_abc, lyrics_for_flash
from faw.models.flash_api import FlashError, FlashModel, MockFlash, StyleRef
from faw.models.flash_local import LocalFlash, older_than
from faw.planner import Planner
from faw.project_store import Grid
from faw.registry import Registry
from faw.retime import RetimeError, pace_factor, retime
from faw.score import rule_score
from faw.separate import AudioCppSeparator

LYRICS = "[Verse]\nCity lights are fading slow\nCounting footsteps on the way back home\n\n[Chorus]\nTake me home tonight\nTake me home tonight"
HEAVY = "74 bpm trip-hop with heavy drums, deep bass, dusty keys and a female vocal"


def sung_song(bpm=74):
    base = rule_score(HEAVY, bpm=bpm, key="C minor", lyrics=LYRICS)
    score, _ = apply_lyrics(base, LYRICS, seed=3)
    return score, arrange(score, score.stems)


# -- instrumental ---------------------------------------------------------------------------------


def test_a_song_without_lyrics_gets_an_instrument_melody_voice():
    score = rule_score(HEAVY, key="C minor", bars=8)
    assert not any(n.syl for n in score.melody)
    abc = flash_score_abc(score)
    assert INSTRUMENT_MELODY_VOICE in abc and 'name="Vocal"' not in abc
    assert "\nV:Ins2\n" in abc and "V:1" not in abc
    assert lyrics_for_flash(score) == INSTRUMENTAL_LYRICS


def test_instrumental_switch_drops_the_words_of_a_sung_song():
    score, _ = sung_song()
    sung = flash_score_abc(score, lyric_lines=True)
    assert 'V:1 name="Vocal"' in sung and "w: " in sung
    inst = flash_score_abc(score, lyric_lines=True, instrumental=True)
    assert INSTRUMENT_MELODY_VOICE in inst and "w:" not in inst
    # The notes are the same; only the voice's name and the words change.
    assert sung.split("\nV:1\n")[1].split("\nw:")[0].split("\n")[0] == inst.split("\nV:Ins2\n")[1].split("\n")[0]
    assert lyrics_for_flash(score) == score.lyrics
    assert lyrics_for_flash(score, True) == INSTRUMENTAL_LYRICS


# -- tempo ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("old, new, factor", [(74, 148, 2.0), (74, 160, 2.0), (148, 74, 0.5), (120, 128, 1.0), (100, 128, 1.0), (90, 128, 2.0), (90, 174, 2.0)])
def test_the_melody_keeps_the_nearest_pace(old, new, factor):
    assert pace_factor(old, new) == factor


def test_tempo_must_be_in_range():
    with pytest.raises(RetimeError):
        pace_factor(120, 400)


def _melody_seconds(score):
    step = 60 / score.bpm / 4
    return [((n.bar * score.steps_per_bar + n.start) * step, n.pitch, n.syl) for n in score.melody]


def test_double_tempo_counts_the_melody_twice_as_long():
    score, parts = sung_song(74)
    res = retime(score, parts, 148)
    assert res.factor == 2 and res.bpm == 148 and res.score.bpm == 148
    assert res.score.bars == score.bars * 2 and len(res.score.chords) == res.score.bars
    assert res.speed == pytest.approx(1.0)  # same length in seconds
    # Every syllable is sung at the same moment as before.
    before, after = _melody_seconds(score), _melody_seconds(res.score)
    assert [(round(t, 3), p, s) for t, p, s in before] == [(round(t, 3), p, s) for t, p, s in after]
    assert [s.start_bar for s in res.score.sections] == [s.start_bar * 2 for s in score.sections]
    # The drums were written again at 148: twice as many hits as the old part.
    old_drums = next(p for p in parts if p.is_drum)
    new_drums = next(p for p in res.parts if p.is_drum)
    assert len(new_drums.notes) > len(old_drums.notes)
    vocal = next(p for p in res.parts if p.track == "vocals")
    assert [n.lyric for n in vocal.notes] == [n.lyric for n in next(p for p in parts if p.track == "vocals").notes]


def test_keep_parts_stretches_every_part():
    score, parts = sung_song(74)
    res = retime(score, parts, 148, rewrite_parts=False)
    for old, new in zip(parts, res.parts):
        assert [(n.start * 2, n.dur * 2) for n in old.notes] == [(n.start, n.dur) for n in new.notes]


def test_half_tempo_halves_even_notes_and_falls_back_on_odd_ones():
    score, parts = sung_song(148)
    even = score.model_copy(update={"melody": [n.model_copy(update={"start": n.start - n.start % 2, "dur": max(2, n.dur - n.dur % 2)}) for n in score.melody]})
    vparts = [Part("vocals", "vocals", 54, notes=[Note(n.bar * 16 + n.start, n.dur, n.pitch, lyric=n.syl) for n in even.melody])]
    res = retime(even, vparts, 74)
    assert res.factor == 0.5 and res.bpm == 74 and res.score.bars == (score.bars + 1) // 2
    odd = score.model_copy(update={"melody": [score.melody[0].model_copy(update={"start": 1, "dur": 3})] + score.melody[1:]})
    res = retime(odd, [], 74)
    assert res.factor == 1 and res.bpm == 148 and "odd 16ths" in res.notes[0]


def test_same_pace_only_changes_the_tempo():
    score, parts = sung_song(120)
    res = retime(score, parts, 126)
    assert res.factor == 1 and res.score.bars == score.bars and res.score.melody == score.melody
    assert [n.start for n in res.parts[0].notes] == [n.start for n in parts[0].notes]


# -- the flow editor -------------------------------------------------------------------------


def _flow(flash_opts=None, tempo=True):
    nodes = [
        {"id": "lyrics", "type": "lyrics", "options": {"text": LYRICS}},
        {"id": "song", "type": "write_song", "options": {"bpm": 74, "bars": 8}},
        {"id": "flash", "type": "flash_song", "options": flash_opts or {}},
    ]
    edges = [{"id": "a", "source": "lyrics", "source_port": "lyrics", "target": "song", "target_port": "lyrics"}]
    if tempo:
        nodes.insert(2, {"id": "tempo", "type": "change_tempo", "options": {"bpm": 148}})
        edges += [
            {"id": "b", "source": "song", "source_port": "midi", "target": "tempo", "target_port": "midi"},
            {"id": "c", "source": "tempo", "source_port": "midi", "target": "flash", "target_port": "midi"},
        ]
    else:
        edges.append({"id": "b", "source": "song", "source_port": "midi", "target": "flash", "target_port": "midi"})
    return Flow.model_validate({"name": "t", "nodes": nodes, "edges": edges})


def test_catalogue_has_the_new_step_and_switches():
    tempo = CATALOG["change_tempo"]
    assert [p.type for p in tempo.inputs] == ["midi"] and [p.type for p in tempo.outputs] == ["midi"]
    names = {o.name for o in CATALOG["flash_song"].options}
    assert {"instrumental", "style_song", "style_start", "style_as"} <= names
    assert CATALOG["flash_song"].version == 2
    assert check_flow(_flow(), Registry.load(), "commercial") == []


def test_flow_changes_the_tempo_and_renders_an_instrumental(tmp_path):
    seen = {}

    class Recording(MockFlash):
        def render(self, **kw):
            seen.update(kw)
            return super().render(**kw)

    runner = FlowRunner(Settings(data_dir=tmp_path, backend="mock"), Registry.load(), flash_factory=lambda speed: Recording())
    out = runner.run(_flow({"instrumental": True}), "commercial")
    assert out["failed"] == []
    tempo = out["nodes"]["tempo"]
    assert any("keeps its pace" in n for n in tempo["notes"])
    song = runner.cache.load(tempo["key"], "midi")
    assert song.score.bpm == 148 and song.grid.bpm == 148
    assert seen["grid"].bpm == 148
    assert seen["lyrics"] == INSTRUMENTAL_LYRICS and INSTRUMENT_MELODY_VOICE in seen["abc"]
    assert "Instrumental, no vocals" in seen["caption"] and "lead vocal" not in seen["caption"]
    assert "style" not in seen  # only passed when a style song is chosen
    assert any("Instrumental" in n for n in out["nodes"]["flash"]["notes"])


def test_flow_tempo_step_needs_a_tempo(tmp_path):
    f = _flow()
    f.nodes[2].options = {}
    runner = FlowRunner(Settings(data_dir=tmp_path, backend="mock"), Registry.load())
    out = runner.run(f, "commercial")
    assert "tempo" in out["failed"]


def test_flow_passes_the_style_passage(tmp_path):
    song = tmp_path / "ref.wav"
    from faw import audio as au

    au.write_wav(song, np.zeros((48000, 2), np.float32), 48000)
    seen = {}

    class Recording(MockFlash):
        def render(self, **kw):
            seen.update(kw)
            return super().render(**kw)

    runner = FlowRunner(Settings(data_dir=tmp_path, backend="mock"), Registry.load(), flash_factory=lambda speed: Recording())
    out = runner.run(_flow({"style_song": str(song), "style_start": 48, "style_as": "both"}, tempo=False), "commercial")
    assert out["failed"] == []
    assert seen["style"] == StyleRef(str(song), 48.0, "both")
    assert any("ref.wav" in n for n in out["nodes"]["flash"]["notes"])


# -- a style from another song, through the ACE Music service -----------------------------------


class FakeAce:
    def __init__(self, encoder=True):
        self.calls = []
        self.encoder = encoder
        self.library = set()

    def handler(self, request):
        path = request.url.path
        self.calls.append((request.method, path, request.content, request.headers))
        if path == "/api/encoder":
            return httpx.Response(200, json={"installed": self.encoder})
        if path == "/api/library/upload":
            self.library.add("a" * 32)
            return httpx.Response(200, json={"id": "a" * 32, "song": {"title": "ref"}})
        if path.endswith("/reference"):
            body = json.loads(request.content)
            start = body.get("start", 61.2)
            return httpx.Response(200, json={"start": start, "end": start + 20, "seconds": 1.5})
        if path == "/api/sessions" and request.method == "POST":
            self.body = json.loads(request.content)
            return httpx.Response(200, json={"id": "s1", "status": "running"})
        if path.startswith("/api/sessions/") and path.count("/") == 3:
            sid = path.rsplit("/", 1)[1]
            if sid in self.library:
                return httpx.Response(200, json={"id": sid})
            return httpx.Response(200, json={"status": "complete", "options": {"seed": 7}})
        if path == "/api/sessions/s1/wav":
            from faw import audio as au

            return httpx.Response(200, content=au.encode_wav(np.zeros((48000, 2), np.float32), 48000))
        return httpx.Response(404, json={})


def _flash(tmp_path, fake):
    s = Settings(data_dir=tmp_path, backend="real")
    return FlashModel(s, client=httpx.Client(base_url=s.flash_url, transport=httpx.MockTransport(fake.handler)), poll_s=0)


def test_style_reference_uploads_once_and_sends_the_clip(tmp_path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF....fake")
    fake = FakeAce()
    m = _flash(tmp_path, fake)
    grid = Grid(bpm=120, beats_per_bar=4, bars=1, sample_rate=48000, key="C major")
    res = m.render(abc="X:1\nK:C\nC4|", caption="c", lyrics="", grid=grid, style=StyleRef(str(ref), 48, "turn"))
    assert fake.body["style"] == "a" * 32 and fake.body["style_turn"] is True and fake.body["style_slot"] is False
    assert res.info["style_start"] == 48 and res.info["style_end"] == 68
    ref_call = next(c for c in fake.calls if c[1].endswith("/reference"))
    assert json.loads(ref_call[2]) == {"kind": "style", "start": 48}
    # The second render finds the song in the library and doesn't upload it again.
    m.render(abc="X:1\nK:C\nC4|", caption="c", lyrics="", grid=grid, style=StyleRef(str(ref)))
    assert sum(1 for c in fake.calls if c[1] == "/api/library/upload") == 1
    last_ref = [c for c in fake.calls if c[1].endswith("/reference")][-1]
    assert json.loads(last_ref[2]) == {"kind": "style"}  # ACE Music chooses the passage


def test_style_reference_says_when_the_encoder_is_missing(tmp_path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"x")
    m = _flash(tmp_path, FakeAce(encoder=False))
    with pytest.raises(FlashError, match="audio encoder"):
        m.style_reference(StyleRef(str(ref)))


def test_style_needs_the_service_and_a_sane_placement(tmp_path):
    with pytest.raises(ValueError):
        StyleRef("x.wav", placement="middle")
    local = LocalFlash(Settings(data_dir=tmp_path, backend="real"))
    grid = Grid(bpm=120, beats_per_bar=4, bars=1, sample_rate=48000, key="C major")
    with pytest.raises(FlashError, match="app or service"):
        local.render(abc="", caption="", lyrics="", grid=grid, style=StyleRef("x.wav"))


# -- audio.cpp on the processor after the graphics card fails -------------------------------------

FAKE_CLI = """\
#!{python}
import struct, sys, wave
args = sys.argv[1:]
backend = args[args.index("--backend") + 1]
out = args[args.index("--out-dir") + 1]
if backend != "cpu":
    print("ggml_cuda: out of memory", file=sys.stderr)
    sys.exit(3)
for name in ("vocals", "instrumental"):
    w = wave.open(f"{{out}}/{{name}}.wav", "wb")
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(44100)
    w.writeframes(b"\\0\\0\\0\\0" * 4410)
    w.close()
"""


def _fake_cli(tmp_path):
    cli = tmp_path / "audiocpp_cli"
    cli.write_text(FAKE_CLI.format(python=sys.executable))
    cli.chmod(cli.stat().st_mode | stat.S_IEXEC)
    return str(cli)


@pytest.mark.skipif(os.name == "nt", reason="the fake program is a script with a #! line")
def test_separator_runs_on_the_processor_when_the_card_fails(tmp_path):
    sep = AudioCppSeparator(_fake_cli(tmp_path), "model.gguf", backend="best")
    stems = sep.separate(np.zeros((4800, 2), np.float32), 48000)
    assert set(stems) == {"vocals", "instrumental"}
    assert sep.last_backend == "cpu" and "out of memory" in sep.last_note


@pytest.mark.skipif(os.name == "nt", reason="the fake program is a script with a #! line")
def test_separator_fallback_can_be_turned_off(tmp_path):
    from faw.separate import SeparatorError

    sep = AudioCppSeparator(_fake_cli(tmp_path), "model.gguf", backend="cuda", cpu_fallback=False)
    with pytest.raises(SeparatorError, match="out of memory"):
        sep.separate(np.zeros((4800, 2), np.float32), 48000)


def test_settings_have_the_fallback_on_by_default(monkeypatch):
    monkeypatch.delenv("FAW_AUDIOCPP_CPU_FALLBACK", raising=False)
    assert Settings().audiocpp_cpu_fallback is True
    monkeypatch.setenv("FAW_AUDIOCPP_CPU_FALLBACK", "0")
    assert Settings().audiocpp_cpu_fallback is False


# -- the planner leaves the graphics card before a music model starts ----------------------------


def test_planner_waits_until_ollama_has_unloaded_the_model():
    polls = {"n": 0}

    def handler(request):
        if request.url.path == "/api/ps":
            polls["n"] += 1
            running = [{"name": "gpt-oss:20b"}] if polls["n"] < 3 else []
            return httpx.Response(200, json={"models": running})
        return httpx.Response(200, json={"message": {"content": "{}"}})

    s = Settings(backend="real", llm_provider="ollama", llm_model="gpt-oss:20b")
    p = Planner(s, client=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://llm"))
    assert p._chat([{"role": "user", "content": "x"}]) == "{}"
    assert polls["n"] == 3
    assert p.wait_unloaded(timeout_s=0) is True


def test_planner_gives_up_waiting_after_the_timeout():
    def handler(request):
        return httpx.Response(200, json={"models": [{"model": "gpt-oss:20b"}]})

    s = Settings(backend="real", llm_provider="ollama", llm_model="gpt-oss:20b")
    p = Planner(s, client=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://llm"))
    assert p.wait_unloaded(timeout_s=0.05, poll_s=0.01) is False


# -- the built-in engine's version -------------------------------------------------------------


def test_setup_pins_acemusic_044_and_check_spots_an_older_one():
    from faw.flash_setup import ACEMUSIC_URL, ACEMUSIC_VERSION

    assert ACEMUSIC_VERSION == "v0.4.4"
    assert ACEMUSIC_URL.format(version=ACEMUSIC_VERSION).endswith("/v0.4.4.zip")
    assert older_than("0.2.2", "v0.4.4") and not older_than("0.4.4", "v0.4.4") and not older_than(None, "v0.4.4")
    assert not older_than("0.5.0", "v0.4.4")


def test_running_setup_again_keeps_the_environment_and_can_pin_another_release(tmp_path):
    from faw.flash_setup import _tag, plan_setup

    from dataclasses import replace

    s = replace(Settings(data_dir=tmp_path, backend="real"), flash_home=tmp_path / "flash", flash_python="")
    fresh = plan_setup(s, base_python=None, use_uv=True, platform="linux")
    assert "Create the Flash environment" in fresh[0].what
    py = s.flash_python_path()
    py.parent.mkdir(parents=True)
    py.write_text("")
    again = plan_setup(s, base_python=None, use_uv=True, platform="linux", version=_tag("0.2.2"))
    assert not any("Create the Flash environment" in st.what for st in again)
    assert any("v0.2.2.zip" in " ".join(st.cmd) for st in again)
