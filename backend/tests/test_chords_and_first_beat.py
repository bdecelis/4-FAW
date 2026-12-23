"""The chord check (chord heard per bar against the score) and first-beat alignment."""

from __future__ import annotations

import json

import numpy as np

from faw import analysis, cleanup
from faw import audio as au
from faw.cli import main as cli_main
from faw.experiments_m1c import M1cOptions, M1cRunner
from faw.models.flash_api import MockFlash
from faw.models.mock import MockModel
from faw.planner import Planner
from faw.project_store import Grid
from faw.separate import get_separators

SR = 48000
C_MAJOR = {0, 2, 4, 5, 7, 9, 11}
HEAVY = "110 bpm nu-metal with heavy drums, distorted bass, palm-muted guitars, synth pads and a male vocal"
LYRICS = "[verse]\nCity lights are calling me\nI keep running through the night\n[chorus]\nHold on hold on\nWe will be alright"


def tones(chords, secs):
    t = np.arange(int(secs * SR)) / SR
    return np.concatenate([sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) * 0.2 for m in c) for c in chords]).astype(np.float32)


def test_match_chord_and_key_prior():
    v = np.zeros(12)
    v[[0, 4, 7]] = 1
    assert analysis.match_chord(v) == (0, "maj")
    v = np.zeros(12)
    v[[9, 0, 4]] = 1
    assert analysis.match_chord(v) == (9, "min")
    # E and G alone: C major and E minor fit about as well; the key tips it.
    v = np.zeros(12)
    v[[4, 7]] = 1
    assert analysis.match_chord(v, key_pcs={2, 4, 6, 7, 9, 11, 1}) == (4, "min")  # D major holds E minor, not C major
    assert analysis.match_chord(v, key_pcs={0, 2, 4, 5, 7, 9, 10}) == (0, "maj")  # F major holds C major, not E minor
    assert analysis.match_chord(np.zeros(12)) is None
    assert analysis.chord_label(None) == "N.C." and analysis.chord_label((10, "min")) == "Bbm"


def test_chord_check_reads_a_progression():
    g = Grid(bpm=120, beats_per_bar=4, bars=5, sample_rate=SR, key="C major")
    x = np.concatenate([tones([[48, 64, 67, 72], [45, 60, 64, 69], [41, 57, 60, 65], [43, 59, 62, 67]], 2.0), np.zeros(2 * SR, np.float32)])
    good = analysis.chord_check(x, SR, g, ["C", "Am", "F", "G", "C"], C_MAJOR)
    assert good["chord_match"] == 1.0 and good["root_match"] == 1.0
    assert good["bars_compared"] == 4 and good["per_bar"][4]["heard"] == "N.C."  # the silent bar is left out
    wrong = analysis.chord_check(x, SR, g, ["G", "F", "Am", "C", "C"], C_MAJOR)
    assert wrong["chord_match"] == 0.0
    # A power chord matches on its root; a minor written as major doesn't count as the chord.
    p = analysis.chord_check(x, SR, g, ["C5", "A", "F", "G", "C"], C_MAJOR)
    assert p["root_match"] == 1.0 and p["chord_match"] == 0.75


def clicks(times, n, rng):
    x = np.zeros(n, np.float32)
    for t in times:
        k = int(t * SR)
        if 0 <= k < n - 200:
            x[k : k + 200] += np.hanning(200) * rng.standard_normal(200) * 0.5
    return x


def test_first_beat_alignment_finds_and_fixes_a_late_start():
    rng = np.random.default_rng(1)
    beat = 0.5
    written = [4 + i * beat for i in range(40)] + [4 + i * beat + 0.25 for i in range(0, 40, 2)]
    n = int(28 * SR)
    late = clicks([t + 1.25 for t in written], n, rng)
    y, rep = cleanup.align_first_beat(late, SR, written, beat_s=beat)
    assert rep["sure"] and rep["applied"] and abs(rep["offset_ms"] - 1250) < 10
    after = cleanup.first_beat_offset(y, SR, written, beat_s=beat)
    assert abs(after["offset_ms"]) < 10
    # Small offsets are left to the timing lock.
    _, small = cleanup.align_first_beat(clicks([t + 0.03 for t in written], n, rng), SR, written, beat_s=beat)
    assert not small["applied"] and "timing lock" in small["why_not"]
    # A stray sound before the song disagrees with the beat pattern, so nothing moves.
    _, stray = cleanup.align_first_beat(clicks([1.0] + [t + 1.25 for t in written], n, rng), SR, written, beat_s=beat)
    assert not stray["sure"] and not stray["applied"]


def test_m1c_with_both_options(store, registry, mock_settings, tmp_path):
    runner = M1cRunner(store, MockModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp", separators=get_separators(mock_settings))
    report = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, key="C minor", chord_check=True, align_first_beat=True, methods=("flash_song",), compare_extract=False))
    fb = report["methods"]["flash_song"]["first_beat"]
    assert "offset_ms" in fb and "applied" in fb
    cc = report["chord_check"]
    files = {r["file"]: r for r in cc["rows"]}
    assert "guides/99-guides-mixed.wav" in files and files["guides/99-guides-mixed.wav"]["part"] == "whole song (baseline)"
    assert any(r["part"] == "Flash's song" for r in cc["rows"])
    assert not any(r["part"] in ("drums", "vocals") for r in cc["rows"])
    base = files["guides/99-guides-mixed.wav"]
    assert base["bars_compared"] > 0 and base["root_match"] is not None
    out = tmp_path / "exp" / report["output_folder"].split("/")[-1]
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "## Chord check" in md and "Flash's first beat" in md
    assert json.loads((out / "results.json").read_text(encoding="utf-8"))["chord_check"]["rows"]

    # Off by default: the first beat is still measured, but nothing moves and no chord check runs.
    plain = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, methods=("flash_song",), compare_extract=False))
    assert "chord_check" not in plain and plain["methods"]["flash_song"]["first_beat"]["applied"] is False

    # The command checks an earlier run's files without rendering again.
    assert cli_main(["chords", str(out / "guides" / "99-guides-mixed.wav"), "--score", str(out), "--json"]) == 0


def test_cli_passes_the_options(monkeypatch, tmp_path):
    seen = {}

    def fake_run(self, opts, progress):
        seen["opts"] = opts
        return {"output_folder": str(tmp_path)}

    monkeypatch.setattr(M1cRunner, "run", fake_run)
    monkeypatch.setenv("FAW_DATA_DIR", str(tmp_path))
    assert cli_main(["m1c", "--chord-check", "--align-first-beat", "--first-beat-max", "3"]) == 0
    o = seen["opts"]
    assert o.chord_check and o.align_first_beat and o.first_beat_max_s == 3.0
    monkeypatch.setenv("FAW_CHORD_CHECK", "yes")
    assert cli_main(["m1c"]) == 0
    assert seen["opts"].chord_check and not seen["opts"].align_first_beat


def test_chords_command_needs_a_score(tmp_path, capsys):
    wav = tmp_path / "a.wav"
    au.write_wav(wav, np.zeros((SR, 2), np.float32), SR)
    assert cli_main(["chords", str(wav), "--score", str(tmp_path)]) == 1
    assert "No score" in capsys.readouterr().out
