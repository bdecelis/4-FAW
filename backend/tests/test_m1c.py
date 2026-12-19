"""Milestone 1c: lyrics set to notes, the MIDI master, separation, clean-up and the runner."""

import csv
import json
import stat
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from faw import audio as au
from faw import cleanup
from faw.arrange import arrange
from faw.config import Settings
from faw.experiments_m1c import DEFAULT_LYRICS, M1cOptions, M1cRunner
from faw.lyrics import abc_lyric_lines, apply_lyrics, flash_score_abc, line_bars, parse_lyrics, song_form, syllabify
from faw.midi import estimate_key, read_midi, score_from_midi, song_midi_bytes
from faw.models.flash_api import MockFlash
from faw.models.mock import MockModel
from faw.planner import Planner
from faw.score import check_score, rule_score
from faw.separate import AudioCppSeparator, MockSeparator, SeparatorError, get_separators, stem_for_track, vocal_split

HEAVY = "110 bpm nu-metal with heavy drums, distorted bass, palm-muted guitars, synth pads and a male vocal"
LYRICS = """[verse]
City lights are fading slow
Counting footsteps on the way back home

[chorus]
Take me home tonight
Take me home tonight"""


def song(lyrics=LYRICS, seed=3):
    base = rule_score(HEAVY, key="C minor", lyrics=lyrics)
    score, sections = apply_lyrics(base, lyrics, seed=seed)
    return score, sections


# -- syllables and the song's form ---------------------------------------------------------------


@pytest.mark.parametrize(
    "word, parts",
    [
        ("City", ["Ci", "ty"]),
        ("home", ["home"]),
        ("footsteps", ["foot", "steps"]),
        ("window", ["win", "dow"]),
        ("borrowed", ["bor", "rowed"]),
        ("tonight,", ["to", "night,"]),
        ("Every", ["Ev", "ery"]),
        ("little", ["lit", "tle"]),
        ("won't", ["won't"]),
    ],
)
def test_syllables(word, parts):
    assert syllabify(word) == parts


def test_lyric_sections_and_form():
    secs = parse_lyrics("Untagged first line\n\n[Chorus]\nTake me home\n[Bridge]\n")
    assert [s.name for s in secs] == ["verse", "chorus"]  # an empty section is dropped
    form, places = song_form(secs, steps_per_bar=16, intro_bars=4, outro_bars=2)
    assert [f["name"] for f in form] == ["intro", "verse", "chorus", "outro"]
    assert form[1]["start_bar"] == 4 and sum(f["bars"] for f in form) == 4 + 2 + 2 + 2
    assert [p.start_bar for p in places] == [4, 6]
    # A long line gets more bars: one eighth per syllable plus a beat of rest.
    assert line_bars(20, 16) == 3 and line_bars(6, 16) == 2


def test_one_note_per_syllable_inside_bars():
    score, secs = song()
    sung = [n for n in score.melody if n.syl]
    syllables = sum(len(line.syllables) for s in secs for line in s.lines)
    assert len(sung) == len(score.melody) == syllables
    assert all(n.start + n.dur <= score.steps_per_bar for n in score.melody)  # nothing crosses a bar line
    steps = [n.bar * 16 + n.start for n in score.melody]
    ends = [n.bar * 16 + n.start + n.dur for n in score.melody]
    assert all(a >= b for a, b in zip(steps[1:], ends[:-1]))  # one note at a time
    errors, stats = check_score(score)
    assert errors == [] and stats["pct_melody_in_scale"] == 100.0
    # The chorus hook repeats: the same words get the same tune.
    chorus = [n.pitch for n in score.melody if n.bar >= score.sections[2].start_bar]
    half = len(chorus) // 2
    assert chorus[:half] == chorus[half:]
    # Nothing is sung in the intro or outro.
    assert all(score.sections[0].bars <= n.bar < score.sections[-1].start_bar for n in score.melody)


def test_flash_lyrics_tag_every_section():
    score, _ = song()
    assert score.lyrics.split("\n\n") == [
        "[Intro]",
        "[Verse]\nCity lights are fading slow\nCounting footsteps on the way back home",
        "[Chorus]\nTake me home tonight\nTake me home tonight",
        "[Outro]",
    ]


def test_flash_score_has_vocal_and_instrument_voices():
    score, _ = song()
    abc = flash_score_abc(score)
    assert 'V:1 name="Vocal"' in abc and 'V:2 name="Instrument"' in abc and "w:" not in abc
    assert abc.index("V:2 name=") < abc.index("K:Cm")
    with_words = flash_score_abc(score, lyric_lines=True)
    assert "w: Ci-ty lights are fa-ding slow Coun-ting foot-steps on the way back home" in with_words
    # One w: line per sung music line, none for the intro.
    assert [x for x in abc_lyric_lines(score.melody, score.bars) if x][0].startswith("Ci-ty")
    bars = abc.split("V:2\n")[1].count("|") + 1
    assert bars == score.bars


# -- the MIDI master -------------------------------------------------------------------------------


def test_midi_master_round_trip(tmp_path):
    score, _ = song()
    parts = arrange(score, score.stems)
    data = song_midi_bytes(score, parts)
    back = read_midi(data)
    assert back.bpm == score.bpm and back.beats_per_bar == 4 and back.key == "C minor"
    assert [m[1] for m in back.markers] == ["intro", "verse", "chorus", "outro"]
    assert back.caption == score.caption
    assert [p.name for p in back.parts] == [p.name for p in parts]
    assert all(b.prompt == a.prompt and b.prompt for a, b in zip(parts, back.parts))
    for a, b in zip(parts, back.parts):
        assert sorted((n.start, n.dur, n.pitch) for n in a.notes) == sorted((n.start, n.dur, n.pitch) for n in b.notes)
    sc, ps = score_from_midi(back, HEAVY)
    assert sc.bars == score.bars and [s.name for s in sc.sections] == [s.name for s in score.sections]
    assert [(n.bar, n.start, n.dur, n.pitch, n.syl) for n in sc.melody] == [(n.bar, n.start, n.dur, n.pitch, n.syl) for n in score.melody]
    assert sc.lyrics == score.lyrics
    roots = [c.rstrip("5m") for c in score.chords]
    assert [c.rstrip("5m") for c in sc.chords] == roots  # same roots; the pads' thirds make them minor/major chords
    assert {s.track for s in sc.stems} == {s.track for s in score.stems}


def test_read_midi_running_status_and_zero_velocity_offs():
    def vlq(n):
        out = [n & 0x7F]
        n >>= 7
        while n:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        return bytes(reversed(out))

    # Type 0, 96 ticks per quarter: A minor key signature, a "Lead vocal" with two sung notes
    # written with running status and note-on velocity 0 as note-off.
    body = (
        b"\x00\xff\x03\x0aLead vocal"
        + b"\x00\xff\x59\x02\x00\x01"
        + b"\x00\xff\x05\x03Hel" + b"\x00\x90\x45\x64"
        + vlq(48) + b"\x45\x00"
        + b"\x00\xff\x05\x02lo" + b"\x00\x48\x64"
        + vlq(96) + b"\x48\x00"
        + b"\x00\xff\x2f\x00"
    )
    data = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big") + (96).to_bytes(2, "big")
    data += b"MTrk" + len(body).to_bytes(4, "big") + body
    m = read_midi(data)
    assert m.key == "A minor" and m.bpm == 120.0
    (p,) = m.parts
    assert p.track == "vocals" and [(n.start, n.dur, n.pitch, n.lyric) for n in p.notes] == [(0, 2, 69, "Hel"), (2, 4, 72, "lo")]


def test_estimate_key():
    score, _ = song()
    assert estimate_key(arrange(score, score.stems)) == "C minor"


# -- separation ---------------------------------------------------------------------------------------


def test_mock_separator_splits_and_adds_back():
    sr = 48000
    t = np.arange(sr) / sr
    x = au.to_stereo((np.sin(2 * np.pi * 80 * t) + np.sin(2 * np.pi * 1000 * t)).astype(np.float32))
    stems = MockSeparator().separate(x, sr)
    v, i = vocal_split(stems, x)
    assert np.allclose(v + i, x, atol=1e-4)
    assert au.rms_db(v) > au.rms_db(i) - 1  # the 1 kHz tone is in the vocal band
    with pytest.raises(SeparatorError):
        vocal_split({"drums": x}, x)
    # Without an instrumental output, it is the mix minus the vocal.
    v2, i2 = vocal_split({"vocals": v}, x)
    assert np.allclose(i2, x - v, atol=1e-5)


def test_stem_names_map_to_tracks():
    stems = {k: None for k in ("drums", "bass", "other", "vocals", "guitar", "piano")}
    assert stem_for_track(stems, "drums") == "drums" and stem_for_track(stems, "keyboard") == "piano"
    assert stem_for_track(stems, "synth") == "other" and stem_for_track({"drums": None}, "synth") is None


def test_audiocpp_command():
    s = AudioCppSeparator("audiocpp_cli", "models/mel-roformer-mlx", backend="cuda", extra_args="--session-option mel_band_roformer.num_overlap=2")
    cmd = s.command(Path("in.wav"), Path("out"))
    assert cmd[:5] == ["audiocpp_cli", "--task", "sep", "--family", "mel_band_roformer"]
    assert cmd[-2:] == ["--session-option", "mel_band_roformer.num_overlap=2"] and "cuda" in cmd
    g = AudioCppSeparator("audiocpp_cli", "m/mel-band-roformer-q8_0.gguf")
    assert "--family" not in g.command(Path("a.wav"), Path("o"))


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shebang script as the fake audio.cpp")
def test_audiocpp_separator_runs_the_program(tmp_path):
    fake = tmp_path / "audiocpp_cli"
    fake.write_text(
        f"#!{sys.executable}\n"
        + textwrap.dedent(
            """
            import sys, numpy as np, soundfile as sf
            a = sys.argv
            src, out = a[a.index("--audio") + 1], a[a.index("--out-dir") + 1]
            x, sr = sf.read(src, always_2d=True)
            assert sr == 44100, sr
            sf.write(out + "/vocals.wav", x * 0.25, sr)
            sf.write(out + "/instrumental.wav", x * 0.75, sr)
            """
        )
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"x")
    sep = AudioCppSeparator(str(fake), str(model))
    assert sep.check()["ok"]
    x = au.to_stereo((0.3 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000)).astype(np.float32))
    v, i = vocal_split(sep.separate(x, 48000), x)
    assert len(v) == len(x) and abs(au.rms_db(v) - (au.rms_db(x) - 12.04)) < 0.5
    # A failing program is reported with its output.
    bad = tmp_path / "bad_cli"
    bad.write_text(f"#!{sys.executable}\nimport sys\nprint('no GPU found', file=sys.stderr)\nsys.exit(3)\n")
    bad.chmod(bad.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(SeparatorError, match="no GPU found"):
        AudioCppSeparator(str(bad), str(model)).separate(x, 48000)


def test_get_separators(tmp_path):
    mock = get_separators(Settings(data_dir=tmp_path, backend="mock"))
    assert isinstance(mock["vocals"], MockSeparator) and mock["stems"] is None
    real = get_separators(Settings(data_dir=tmp_path, backend="real", vocal_separator_model=str(tmp_path / "missing"), audiocpp_cli="/no/such/cli"))
    assert real["vocals"] is None and "FAW_AUDIOCPP_CLI" in real["why"]["vocals"]


# -- clean-up ----------------------------------------------------------------------------------------------


def clicks(sr, times, shift):
    rng = np.random.default_rng(1)
    x = np.zeros((int(sr * (max(times) + 1)), 2), np.float32)
    for t in times:
        i = int((t + shift) * sr)
        x[i : i + 300] += (rng.standard_normal((300, 2)) * np.exp(-np.arange(300) / 60)[:, None]).astype(np.float32)
    return x


def test_timing_lock_moves_late_stems_onto_the_notes():
    sr = 48000
    times = [0.5 + 0.25 * i for i in range(40)]
    x = clicks(sr, times, 0.035)
    y, rep = cleanup.timing_lock(x, sr, times)
    assert 28 <= rep["lag_ms"] <= 38
    assert cleanup.onset_offsets_ms(y, sr, times)["median_ms"] < cleanup.onset_offsets_ms(x, sr, times)["median_ms"] - 20
    # On time already: nothing moves.
    z = clicks(sr, times, 0.0)
    out, rep0 = cleanup.timing_lock(z, sr, times)
    assert rep0["lag_ms"] == 0.0 and np.array_equal(out, z)


def test_timing_lock_per_section():
    sr = 48000
    times = [0.5 + 0.25 * i for i in range(40)]
    x = clicks(sr, [t for t in times if t < 5], 0.03) + 0
    x2 = clicks(sr, [t for t in times if t >= 5], -0.02)
    n = max(len(x), len(x2))
    x = au.fit_length(x, n) + au.fit_length(x2, n)
    y, rep = cleanup.timing_lock(x, sr, times, [(0, 5), (5, n / sr)])
    assert rep["segments_ms"][0] > 20 and rep["segments_ms"][1] < -10
    assert cleanup.onset_offsets_ms(y, sr, times)["median_ms"] < 8


def test_midi_gate_mutes_the_gaps():
    sr = 48000
    x = np.full((sr * 6, 2), 0.1, np.float32)
    notes = [(1.0, 2.0, 60), (4.0, 5.0, 60)]
    assert cleanup.gap_leak_db(x, sr, notes) == 0.0
    y = cleanup.midi_gate(x, sr, notes)
    assert cleanup.gap_leak_db(y, sr, notes) <= -39.9
    assert np.allclose(y[int(1.5 * sr)], 0.1)  # untouched while the part plays
    assert np.max(np.abs(np.diff(y[:, 0]))) < 0.01  # faded, no clicks


# -- the runner ------------------------------------------------------------------------------------


def test_m1c_runner_end_to_end(store, registry, mock_settings, tmp_path):
    seps = get_separators(mock_settings)
    runner = M1cRunner(store, MockModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp", separators=seps)
    report = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, key="C minor"))
    out = tmp_path / "exp" / report["output_folder"].split("/")[-1]
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert set(data["methods"]) == {"flash_song", "guide_cover_70"}
    assert data["score"]["sung_notes"] == data["score"]["melody_notes"] > 0
    for f in ("score/song.mid", "score/song.abc", "score/lyrics.txt", "flash_song/00-flash-full-mix.wav",
              "flash_song/10-vocals-separated.wav", "flash_song/11-vocals-separated-clean.wav", "flash_song/12-vocals-extract.wav",
              "guide_cover_70/99-stems-mixed.wav", "guide_cover_70/97-instruments-only.wav", "report.md", "listening-sheet.csv"):
        assert (out / f).exists(), f
    fs = data["methods"]["flash_song"]
    assert {"vocals (separated)", "vocals (ACE-Step extract)", "drums", "bass"} <= set(fs["stems"])
    v = fs["stems"]["vocals (separated)"]["clean"]
    assert v["gap_leak_db_after"] <= v["gap_leak_db_before"]
    assert data["methods"]["guide_cover_70"]["with_flash_vocal"] is True
    # Flash got the lyrics with a tag per section and the two-voice score.
    assert "[Verse]\nCity lights" in (out / "score/lyrics.txt").read_text(encoding="utf-8")
    assert 'V:2 name="Instrument"' in (out / "score/song.abc").read_text(encoding="utf-8")
    rows = list(csv.reader(open(out / "listening-sheet.csv", encoding="utf-8")))
    assert rows[0][0] == "method" and any("vocals-separated-clean" in r[2] for r in rows)
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "## The vocal" in md and "Syllables on time" in md
    ids = {p["id"] for p in store.list()}
    assert {m["project_id"] for m in data["methods"].values()} <= ids

    # The MIDI master can be fed back in (as after editing it in a DAW).
    again = runner.run(M1cOptions(description=HEAVY, midi=str(out / "score/song.mid"), methods=("flash_song",), compare_extract=False, lyric_lines=True))
    a = again["score"]
    assert a["source"].startswith("MIDI file") and a["bars"] == data["score"]["bars"] and a["sung_notes"] == data["score"]["sung_notes"]
    out2 = tmp_path / "exp" / again["output_folder"].split("/")[-1]
    assert "w: Ci-ty" in (out2 / "score/song.abc").read_text(encoding="utf-8")


def test_m1c_without_a_separator_uses_extract(store, registry, mock_settings, tmp_path):
    runner = M1cRunner(store, MockModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp", separators={"why": {"vocals": "no model set"}})
    report = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, methods=("flash_song",)))
    fs = report["methods"]["flash_song"]
    assert "vocals (ACE-Step extract)" in fs["stems"] and "vocals (separated)" not in fs["stems"]
    assert any("No vocal separator" in n for n in fs["notes"])


def test_default_lyrics_have_a_verse_and_chorus():
    assert [s.name for s in parse_lyrics(DEFAULT_LYRICS)] == ["verse", "chorus"]


def test_cli_parses_m1c(monkeypatch, tmp_path):
    from faw import cli

    seen = {}

    def fake_run(self, opts, progress):
        seen["opts"] = opts
        return {"output_folder": str(tmp_path)}

    monkeypatch.setattr(M1cRunner, "run", fake_run)
    monkeypatch.setenv("FAW_DATA_DIR", str(tmp_path))
    lyr = tmp_path / "l.txt"
    lyr.write_text("[Verse]\nHello there", encoding="utf-8")
    assert cli.main(["m1c", "--lyrics-file", str(lyr), "--strengths", "0.5,0.9", "--lyric-lines", "--no-gate"]) == 0
    o = seen["opts"]
    assert o.lyrics.startswith("[Verse]") and o.cover_strengths == (0.5, 0.9) and o.lyric_lines and not o.gate and o.lock



# -- when ACE-Step isn't there -----------------------------------------------------------------------


class _DownModel(MockModel):
    """ACE-Step that refuses every connection, after Flash has rendered."""

    def check(self):
        return {"ok": False, "detail": "Cannot reach ACE-Step at http://127.0.0.1:8001: [WinError 10061] refused"}

    def generate(self, req, progress=None):
        import httpx

        raise httpx.ConnectError("[WinError 10061] No connection could be made")


def test_m1c_stops_before_flash_when_acestep_is_down(store, registry, mock_settings, tmp_path, capsys):
    from faw import cli

    runner = M1cRunner(store, _DownModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp", separators=get_separators(mock_settings))
    assert cli._run_experiment(runner, M1cOptions(description=HEAVY, lyrics=LYRICS)) == 1
    out = capsys.readouterr().out
    assert "Cannot reach ACE-Step" in out and "acestep-api" in out and "Traceback" not in out
    assert not (tmp_path / "exp").exists()
    # Only the parts that need it are named; with both separators and no comparison, nothing does.
    seps = dict(get_separators(mock_settings), stems=object())
    r2 = M1cRunner(store, _DownModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp", separators=seps)
    assert r2.acestep_uses(M1cOptions(methods=("flash_song",), compare_extract=False, mode="experimental")) == []
    assert len(r2.acestep_uses(M1cOptions())) == 3


def test_m1c_keeps_the_flash_song_when_acestep_fails_mid_run(store, registry, mock_settings, tmp_path, capsys):
    from faw import cli

    runner = M1cRunner(store, _DownModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp", separators=get_separators(mock_settings))
    runner.acestep_uses = lambda opts: []  # pretend the check passed, then ACE-Step goes away
    report = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1))
    out = tmp_path / "exp" / report["output_folder"].split("/")[-1]
    fs = report["methods"]["flash_song"]
    assert "vocals (separated)" in fs["stems"] and "vocals (ACE-Step extract)" not in fs["stems"]
    assert any("no comparison" in n for n in fs["notes"]) and any("instruments from there on are missing" in n for n in fs["notes"])
    assert "guide_cover_70" not in report["methods"] and report["problems"]
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "**Problems:**" in md and (out / "flash_song" / "00-flash-full-mix.wav").is_file()

    # Without a vocal separator the run can't go on; the CLI says how to skip the render next time.
    r3 = M1cRunner(store, _DownModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp3", separators={"why": {}})
    r3.acestep_uses = lambda opts: []
    assert cli._run_experiment(r3, M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, methods=("flash_song",))) == 1
    printed = capsys.readouterr().out
    assert "ACE-Step failed" in printed and "faw m1c --reuse" in printed


def test_m1c_reuse_skips_the_flash_render(store, registry, mock_settings, tmp_path, monkeypatch):
    from faw import cli

    runner = M1cRunner(store, MockModel(), MockFlash(), Planner(mock_settings), registry, tmp_path / "exp", separators=get_separators(mock_settings))
    first = runner.run(M1cOptions(description=HEAVY, lyrics=LYRICS, intro_bars=1, outro_bars=1, methods=("flash_song",), compare_extract=False))
    prev = tmp_path / "exp" / first["output_folder"].split("/")[-1]

    class NoRender(MockFlash):
        def render(self, **kw):
            raise AssertionError("Flash should not render when reusing")

    r2 = M1cRunner(store, MockModel(), NoRender(), Planner(mock_settings), registry, tmp_path / "exp", separators=get_separators(mock_settings))
    again = r2.run(M1cOptions(description=HEAVY, midi=str(prev / "score/song.mid"), flash_wav=str(prev / "flash_song/00-flash-full-mix.wav"), methods=("flash_song",), compare_extract=False))
    assert any("reused" in n for n in again["methods"]["flash_song"]["notes"])
    assert again["score"]["bars"] == first["score"]["bars"]

    # The CLI flag fills in both paths, and refuses a folder without a Flash song.
    seen = {}
    monkeypatch.setattr(M1cRunner, "run", lambda self, opts, progress: seen.setdefault("opts", opts) and {"output_folder": "x"})
    monkeypatch.setenv("FAW_DATA_DIR", str(tmp_path))
    assert cli.main(["m1c", "--reuse", str(prev)]) == 0
    assert seen["opts"].flash_wav.endswith("00-flash-full-mix.wav") and seen["opts"].midi.endswith("song.mid")
    assert cli.main(["m1c", "--reuse", str(tmp_path / "nothing")]) == 1
