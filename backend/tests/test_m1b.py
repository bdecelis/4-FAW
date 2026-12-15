"""Milestone 1b: score, arranger, guide render, Flash adapter, checks and the runner."""

import csv
import json

import httpx
import numpy as np
import pytest

from faw import analysis
from faw import audio as au
from faw.arrange import arrange, midi_bytes, part_to_abc
from faw.config import Settings
from faw.experiments_m1b import M1bOptions, M1bRunner
from faw.models.flash_api import FlashError, FlashModel, MockFlash
from faw.models.mock import MockModel
from faw.planner import Planner
from faw.project_store import Grid
from faw.render import render_parts
from faw.score import (
    Key,
    ScorePlanner,
    check_score,
    chord_pcs,
    note_to_midi,
    parse_melody_bar,
    rule_score,
    score_to_abc,
)

HEAVY = "110 bpm nu-metal with heavy drums, distorted bass, palm-muted guitars, synth pads and a male vocal"


# -- theory ------------------------------------------------------------------------------


def test_keys_and_chords():
    assert Key("C minor").scale == (0, 2, 3, 5, 7, 8, 10)
    assert Key("C minor").abc == "Cm"
    assert Key("A minor").relative().name == "C major"
    assert Key("Eb major").signature["B"] == -1 and Key("Eb major").signature["E"] == -1
    assert Key("F# minor").signature["F"] == 1
    assert chord_pcs("Ab5") == {8, 3}
    assert chord_pcs("Cm7") == {0, 3, 7, 10}
    assert note_to_midi("C4") == 60 and note_to_midi("Eb3") == 51
    with pytest.raises(ValueError):
        Key("H minor")


def test_melody_bars_must_fill_the_bar():
    notes = parse_melody_bar("G4:4 r:4 Eb4:8", 0, 16)
    assert [(n.start, n.dur, n.pitch) for n in notes] == [(0, 4, 67), (8, 8, 63)]
    with pytest.raises(ValueError, match="add up to 12"):
        parse_melody_bar("G4:4 F4:8", 0, 16)


@pytest.mark.parametrize(
    "desc,key",
    [(HEAVY, "C minor"), ("dusty 90 bpm boom bap with Rhodes and upright bass", "A minor"), ("bright pop with piano", "Eb major")],
)
def test_rule_score_passes_the_theory_check(desc, key):
    s = rule_score(desc, key=key, bars=16, lyrics="[verse]\nla la", seed=3)
    errors, stats = check_score(s)
    assert errors == []
    assert stats["pct_melody_in_scale"] == 100.0
    assert len(s.chords) == 16 and s.key == key
    assert any(st.track == "vocals" for st in s.stems)


def test_heavy_styles_get_power_chords():
    s = rule_score(HEAVY, bars=8)
    assert all(c.endswith("5") for c in s.chords)
    assert s.bpm == 110


def test_check_score_finds_problems():
    s = rule_score(HEAVY, key="C minor", bars=8)
    s.chords[2] = "E"  # E major is not in C minor
    s.melody[0].pitch = 64  # E natural
    errors, _ = check_score(s)
    assert any("E" in e and "chord" in e.lower() for e in errors)
    assert any("melody" in e.lower() for e in errors)


def test_abc_uses_the_key_signature():
    s = rule_score(HEAVY, key="C minor", bars=4)
    abc = score_to_abc(s, "Test")
    assert "K:Cm" in abc and "M:4/4" in abc and "Q:1/4=110" in abc
    assert "=E" not in abc  # Eb is in the signature, so no accidentals for in-key notes
    assert abc.rstrip().endswith("]")
    bars = abc.split("V:1", 1)[1].count("|") + 1
    assert bars == 4


# -- score planner with a language model -------------------------------------------------------


def _lead_sheet(bars=4, bad=False):
    melody = ["G4:4 F4:4 Eb4:4 D4:4", "C4:8 r:8", "Eb4:4 F4:4 G4:8", "C4:16"][:bars]
    if bad:
        melody[0] = "G4:4 F4:4"  # too short
    return json.dumps(
        {
            "caption": "nu-metal, heavy",
            "bpm": 110,
            "key": "C minor",
            "beats_per_bar": 4,
            "bars": bars,
            "sections": [{"name": "verse", "start_bar": 0, "bars": bars}],
            "chords": ["Cm", "Ab", "Bb", "Cm"][:bars],
            "melody": melody,
            "stems": [{"name": "drums", "track": "drums", "prompt": "heavy drums"}, {"name": "bass", "track": "bass", "prompt": "bass"}],
        }
    )


def test_score_planner_repairs_then_accepts(tmp_path, monkeypatch):
    planner = Planner(Settings(data_dir=tmp_path, backend="real"))
    replies = iter([_lead_sheet(bad=True), _lead_sheet()])
    seen = []
    monkeypatch.setattr(planner, "_chat", lambda messages: (seen.append(messages[-1]["content"]), next(replies))[1])
    score, log = ScorePlanner(planner).plan("nu-metal", bars=4, key="C minor", bpm=110)
    assert len(log["attempts"]) == 2 and log["attempts"][0]["errors"] and not log["attempts"][1]["errors"]
    assert "problems" in seen[1]
    assert score.chords == ["Cm", "Ab", "Bb", "Cm"] and len(score.melody) == 9


def test_score_planner_falls_back_to_rules(tmp_path, monkeypatch):
    planner = Planner(Settings(data_dir=tmp_path, backend="real"))
    monkeypatch.setattr(planner, "_chat", lambda messages: "not json")
    score, log = ScorePlanner(planner).plan(HEAVY, bars=4)
    assert len(log["attempts"]) == 3
    assert score.source == "rule-score" and "theory check" in score.notes
    assert check_score(score)[0] == []


# -- arranger and guide render ------------------------------------------------------------------


def test_arranged_parts_stay_in_key_and_on_the_grid():
    s = rule_score(HEAVY, key="C minor", bars=8, lyrics="la")
    parts = arrange(s, s.to_plan(include_vocals=True).stems)
    assert [p.track for p in parts] == ["drums", "bass", "guitar", "synth", "vocals"]
    scale = set(Key("C minor").scale)
    for p in parts:
        assert p.notes, p.name
        assert all(0 <= n.start < 8 * 16 and n.dur >= 1 for n in p.notes)
        if p.pitched:
            assert {n.pitch % 12 for n in p.notes} <= scale, p.name


def test_midi_file_and_part_abc():
    s = rule_score(HEAVY, bars=4)
    parts = arrange(s, s.to_plan(include_vocals=False).stems)
    data = midi_bytes(parts, s.bpm)
    assert data[:4] == b"MThd" and data.count(b"MTrk") == len(parts) + 1
    abc = part_to_abc(next(p for p in parts if p.track == "bass"), s)
    assert "K:Cm" in abc and "bass" in abc.lower()


def test_builtin_guide_render():
    s = rule_score(HEAVY, bars=2)
    grid = Grid(bpm=s.bpm, beats_per_bar=4, bars=2, sample_rate=48000, key=s.key)
    parts = arrange(s, s.to_plan(include_vocals=False).stems)
    audio, renderer = render_parts(parts, grid, fluidsynth="no-such-fluidsynth", soundfont="")
    assert renderer == "built-in synth"
    for name, x in audio.items():
        assert x.shape == (grid.length, 2) and au.rms_db(x) > -40, name


# -- checks -----------------------------------------------------------------------------------


def _tones(pcs_per_beat, bpm=120, sr=48000, base=48):
    beat = 60 / bpm
    out = []
    notes = []
    for i, pc in enumerate(pcs_per_beat):
        t = np.arange(int(beat * sr)) / sr
        f = 440 * 2 ** ((base + pc - 69) / 12)
        out.append(np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t))
        notes.append((i * beat, (i + 1) * beat, base + pc))
    x = np.concatenate(out).astype(np.float32) * 0.3
    return np.repeat(x[:, None], 2, axis=1), notes


def test_key_checks_on_a_bass_line():
    line = [0, 0, 8, 10, 0, 7, 3, 5] * 3  # C minor bass notes in octave 3
    x, notes = _tones(line)
    k = Key("C minor")
    assert analysis.key_rank(x, 48000, k.scale) == 1
    assert analysis.key_fit(x, 48000, k.scale) > 0.85
    assert analysis.key_rank(x, 48000, Key("C# minor").scale) > 1
    good = analysis.score_adherence(x, 48000, notes)
    wrong = analysis.score_adherence(x, 48000, [(a, b, p + 1) for a, b, p in notes])
    assert good["margin"] > 0.3 and good["margin"] > wrong["margin"]


def test_drum_onset_f1(grid):
    from tests.conftest import click_track

    x = click_track(grid, step_beats=1.0)
    times = [i * 0.5 for i in range(int(grid.duration_s / 0.5))]
    assert analysis.onset_f1(x, grid.sample_rate, times) > 0.8
    assert analysis.onset_f1(x, grid.sample_rate, [t + 0.25 for t in times]) < 0.3


# -- Flash adapter ------------------------------------------------------------------------------


def _flash_server(grid, status="complete"):
    state = {"body": None, "polls": 0}
    wav = au.encode_wav(np.full((grid.length + 100, 2), 0.2, np.float32), grid.sample_rate)

    def handler(request: httpx.Request):
        p = request.url.path
        if p == "/api/sessions" and request.method == "POST":
            state["body"] = json.loads(request.content)
            return httpx.Response(200, json={"id": "s1", "status": "created"})
        if p == "/api/sessions/s1":
            state["polls"] += 1
            st = "running" if state["polls"] < 2 else status
            return httpx.Response(200, json={"id": "s1", "status": st, "options": {"seed": 42}})
        if p == "/api/sessions/s1/wav":
            return httpx.Response(200, content=wav)
        if p == "/api/sessions/s1/score":
            return httpx.Response(200, json={"abc": "X:1\nK:Cm\nC", "source": "generated", "seconds": 1})
        return httpx.Response(404)

    return state, handler


def _flash(handler):
    s = Settings(backend="real")
    return FlashModel(s, client=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://flash"), poll_s=0)


def test_flash_render_sends_the_score(grid):
    state, handler = _flash_server(grid)
    res = _flash(handler).render(abc="X:1\nK:Am\nA", caption="metal", lyrics="[verse]\nhi", grid=grid, seed=7)
    body = state["body"]
    assert body["score"].startswith("X:1") and body["lyrics"] == "[verse]\nhi" and body["seed"] == 7
    assert body["bpm"] == 120 and body["keyscale"] == "A minor" and body["timesignature"] == 4
    assert body["duration"] == pytest.approx(grid.duration_s) and body["streaming"] is False
    assert res.audio.shape == (grid.length, 2) and res.seed == 42 and res.model_id == "ace-music-v1-flash"
    assert res.info["followed_score"].startswith("X:1")


def test_flash_failure_is_reported(grid):
    _, handler = _flash_server(grid, status="failed")
    with pytest.raises(FlashError, match="failed"):
        _flash(handler).render(abc="X:1", caption="", lyrics="", grid=grid)


def test_flash_needs_a_commercial_licence_note(registry):
    e = registry.check("ace-music-v1-flash", "commercial", "score_render")
    assert e.tier == "conditional" and any("written licence" in c for c in e.conditions)


# -- the runner --------------------------------------------------------------------------------


def test_m1b_runner_writes_report_scores_and_projects(store, registry, mock_settings, tmp_path):
    runner = M1bRunner(store, MockModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp")
    report = runner.run(M1bOptions(bars=4, cover_strengths=(0.5, 0.9), key="C minor"))
    out = tmp_path / "exp" / report["output_folder"].split("/")[-1]
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert set(data["methods"]) == {"flash_song", "flash_part", "control", "guide_cover_50", "guide_cover_90"}
    assert data["score"]["check_errors"] == [] and data["score"]["key"] == "C minor"
    ids = {p["id"] for p in store.list()}
    assert {m["project_id"] for m in data["methods"].values()} <= ids
    for f in ("score/song.abc", "score/parts.mid", "score/song.json", "guides/99-guides-mixed.wav",
              "flash_song/00-flash-full-mix.wav", "flash_part/bass.abc", "control/00-generated-full-mix.wav",
              "guide_cover_90/99-stems-mixed.wav", "report.md"):
        assert (out / f).exists(), f
    # Vocals come from the Flash song; the guide method restyles instruments only.
    assert "vocals" in data["methods"]["flash_song"]["stems"]
    assert "vocals" not in data["methods"]["guide_cover_50"]["stems"]
    # On the mock, guide covers keep the score's notes and key.
    g = data["summary"]["methods"]["guide_cover_90"]
    assert g["stems_in_key"] == g["stems_pitched"] and g["mean_score_margin"] > 0.3
    rows = list(csv.reader(open(out / "listening-sheet.csv", encoding="utf-8")))
    assert rows[0][0] == "method" and len(rows) > 15
    report_md = (out / "report.md").read_text(encoding="utf-8")
    assert "Stems in key" in report_md and "Route A" in report_md


def test_m1b_runner_keeps_non_ascii_prompts(store, registry, mock_settings, tmp_path):
    runner = M1bRunner(store, MockModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp")
    desc = "110 bpm nu‑metal with drums, bass and guitar"
    report = runner.run(M1bOptions(description=desc, bars=2, methods=("guide_cover",), cover_strengths=(0.7,), vocals=False))
    out = tmp_path / "exp" / report["output_folder"].split("/")[-1]
    assert "‑" in (out / "report.md").read_text(encoding="utf-8")
    assert list(report["methods"]) == ["guide_cover_70"]


def test_m1b_rejects_unknown_methods(store, registry, mock_settings, tmp_path):
    runner = M1bRunner(store, MockModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp")
    with pytest.raises(ValueError):
        runner.run(M1bOptions(methods=("nope",)))
