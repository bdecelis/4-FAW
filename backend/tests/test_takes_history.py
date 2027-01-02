"""Matched-loudness takes, comps, bar retakes and going back (ideas from Composer)."""

import json
import sqlite3

import numpy as np
import pytest

from faw import loudness as ld
from faw.models.mock import MockModel
from faw.pipeline import StemBuilder
from faw.planner import rule_plan
from faw.project_store import HISTORY_KEEP, Project
from faw.takes import comp_takes, equal_power_weights, runs_from_bar_takes


def tone(n: int, sr: int, hz: float, amp: float, channels: str = "both") -> np.ndarray:
    t = np.arange(n) / sr
    s = (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    x = np.zeros((n, 2), np.float32)
    if channels in ("both", "left"):
        x[:, 0] = s
    if channels in ("both", "right"):
        x[:, 1] = s
    return x


# -- loudness ------------------------------------------------------------------------
def test_full_scale_sine_in_one_channel_reads_minus_three_lufs():
    # BS.1770's own check: a 0 dBFS 997 Hz sine in one channel is -3.01 LUFS.
    sr = 48000
    value = ld.integrated_lufs(tone(sr * 5, sr, 997, 1.0, "left"), sr)
    assert value == pytest.approx(-3.01, abs=0.1)


def test_loudness_follows_level_and_ignores_silence():
    sr = 48000
    loud = tone(sr * 4, sr, 440, 0.5)
    quiet = tone(sr * 4, sr, 440, 0.05)
    assert ld.integrated_lufs(loud, sr) - ld.integrated_lufs(quiet, sr) == pytest.approx(20, abs=0.2)
    # Silence around a sound is gated out: the value stays that of the sound.
    padded = np.concatenate([np.zeros((sr * 4, 2), np.float32), loud, np.zeros((sr * 4, 2), np.float32)])
    assert ld.integrated_lufs(padded, sr) == pytest.approx(ld.integrated_lufs(loud, sr), abs=0.5)
    assert ld.integrated_lufs(np.zeros((sr, 2), np.float32), sr) is None


def test_match_db_is_limited_and_safe_for_silence():
    assert ld.match_db(-20, -14) == 6
    assert ld.match_db(-40, -14) == ld.MAX_MATCH_DB
    assert ld.match_db(None, -14) == 0 and ld.match_db(-20, None) == 0


# -- takes in the project ------------------------------------------------------------
@pytest.fixture
def song(store):
    p = store.create("takes", "commercial", bpm=120, bars=4)
    tid = p.add_track("keys", "keyboard")
    g = p.grid()
    a = p.add_take(tid, tone(g.length, g.sample_rate, 220, 0.4), label="a")
    b = p.add_take(tid, tone(g.length, g.sample_rate, 330, 0.1), label="b")
    return p, tid, a, b


def test_snapshot_gives_each_take_its_matching_gain(song):
    p, tid, a, b = song
    track = p.snapshot()["tracks"][0]
    takes = {t["id"]: t for t in track["takes"]}
    assert takes[a]["match_db"] == 0
    # Take b is 12 dB quieter (0.1 vs 0.4), so it is raised to match take a.
    assert takes[b]["match_db"] == pytest.approx(12.04, abs=0.2)
    assert track["reference_lufs"] == takes[a]["loudness_lufs"]


def test_loudness_is_measured_for_audio_stored_before_the_table_existed(song):
    p, tid, a, b = song
    with sqlite3.connect(p.db_path) as c:
        c.execute("DELETE FROM audio_loudness")
    fresh = Project(p.folder)
    assert fresh.loudness(fresh.take(a)["audio_hash"]) is not None


def test_runs_and_equal_power_weights():
    runs = runs_from_bar_takes(["a", "a", "b", "a"])
    assert [(r.take_id, r.start_bar, r.end_bar) for r in runs] == [("a", 0, 2), ("b", 2, 3), ("a", 3, 4)]
    w = equal_power_weights(1000, [400], 100)
    assert w[0][:350].min() == 1 and w[0][450:].max() == 0
    assert w[1][:350].max() == 0 and w[1][450:].min() == 1
    power = w[0] ** 2 + w[1] ** 2
    assert np.allclose(power, 1, atol=1e-6)


def test_comp_keeps_chosen_bars_exactly_and_levels_them(song):
    p, tid, a, b = song
    g = p.grid()
    new = comp_takes(p, tid, [a, b, b, a], crossfade_ms=10)
    assert p.track(tid)["active_take_id"] == new
    y = p.load_audio(p.take(new)["audio_hash"])
    xa = p.load_audio(p.take(a)["audio_hash"])
    xb = p.load_audio(p.take(b)["audio_hash"])
    half = int(0.005 * g.sample_rate) + 1
    bar = g.bar_to_sample(1)
    # Bar 1 is take a untouched, away from the crossfade.
    assert np.array_equal(y[: bar - half], xa[: bar - half])
    # Bars 2-3 are take b, raised about 12 dB to take a's loudness.
    mid = slice(bar + half, g.bar_to_sample(3) - half)
    gain = np.abs(y[mid]).max() / np.abs(xb[mid]).max()
    assert 20 * np.log10(gain) == pytest.approx(12.04, abs=0.3)
    tk = p.take(new)
    rec = p.recipe(tk["recipe_id"])
    assert tk["label"] == "comp" and tk["parent_take_id"] == b
    assert rec["task"] == "comp" and rec["model_id"] == "faw-edit"
    assert [(s["take_id"], s["start_bar"], s["end_bar"]) for s in rec["settings"]["segments"]] == [(a, 0, 1), (b, 1, 3), (a, 3, 4)]


def test_comp_without_matching_keeps_levels(song):
    p, tid, a, b = song
    g = p.grid()
    new = comp_takes(p, tid, [b, b, b, b], match_loudness=False)
    y = p.load_audio(p.take(new)["audio_hash"])
    assert np.allclose(y, p.load_audio(p.take(b)["audio_hash"]))


def test_comp_checks_its_input(song, store):
    p, tid, a, b = song
    with pytest.raises(ValueError, match="one take per bar"):
        comp_takes(p, tid, [a, b])
    other = p.add_track("bass", "bass")
    g = p.grid()
    c = p.add_take(other, tone(g.length, g.sample_rate, 55, 0.3))
    with pytest.raises(ValueError, match="not on this track"):
        comp_takes(p, tid, [a, c, a, a])


def test_comp_of_generated_takes_keeps_their_models_for_the_licence_audit(store, registry):
    plan = rule_plan("90 bpm boom bap with rhodes and upright bass", bars=4)
    p = store.create("song", "commercial", bpm=plan.bpm, key=plan.key, bars=plan.bars)
    builder = StemBuilder(p, MockModel(), registry)
    built = builder.build_layered(plan)
    bass = next(x for x in built if x.name == "bass")
    second = builder.regenerate(bass.track_id, seed=5)
    comp = comp_takes(p, bass.track_id, [bass.take_id, second, second, bass.take_id])
    assert p.take_model_ids(comp) == ["faw-edit", "mock-synth"]
    assert "mock-synth" in p.model_ids_in_use()
    # The comp listened to what its sources listened to, so it is not marked stale.
    assert comp not in p.stale_takes()
    assert p.recipe(p.take(comp)["recipe_id"])["context_take_ids"] == [built[0].take_id]


def test_audit_sees_the_models_inside_a_comp(store, registry):
    p = store.create("song", "commercial", bars=2)
    tid = p.add_track("vocals", "vocals")
    g = p.grid()
    rid = p.add_recipe(task="text2music", method="test", model_id="yue", prompt="x")
    t1 = p.add_take(tid, tone(g.length, g.sample_rate, 300, 0.3), recipe_id=rid)
    t2 = p.add_take(tid, tone(g.length, g.sample_rate, 400, 0.3))
    comp_takes(p, tid, [t1, t2])
    assert registry.audit(p.model_ids_in_use(), "commercial") == ["yue"]


# -- bar retake ----------------------------------------------------------------------
def test_retake_changes_only_the_chosen_bars(store, registry):
    p = store.create("song", "commercial", bpm=120, bars=4)
    tid = p.add_track("lead", "synth")
    g = p.grid()
    first = p.add_take(tid, tone(g.length, g.sample_rate, 220, 0.3), label="imported")
    builder = StemBuilder(p, MockModel(), registry)
    new = builder.retake_bars(tid, 1, 3, seed=77)
    old = p.load_audio(p.take(first)["audio_hash"])
    y = p.load_audio(p.take(new)["audio_hash"])
    half = int(0.010 * g.sample_rate) + 1
    a, b = g.bar_to_sample(1), g.bar_to_sample(3)
    assert np.array_equal(y[: a - half], old[: a - half])
    assert np.array_equal(y[b + half :], old[b + half :])
    assert not np.allclose(y[a + half : b - half], old[a + half : b - half])
    tk = p.take(new)
    rec = p.recipe(tk["recipe_id"])
    assert tk["label"] == "bars 2-3 retake" and tk["parent_take_id"] == first
    assert rec["task"] == "repaint" and rec["method"] == "bar_retake"
    assert (rec["bar_start"], rec["bar_end"]) == (1, 3)
    assert rec["seed"] == 77 and rec["settings"]["source_take_ids"] == [first]
    assert p.track(tid)["active_take_id"] == new


def test_retake_of_a_generated_stem_keeps_its_prompt_lyrics_and_context(store, registry):
    plan = rule_plan("90 bpm boom bap with rhodes and upright bass", bars=4)
    p = store.create("song", "commercial", bpm=plan.bpm, key=plan.key, bars=plan.bars)
    builder = StemBuilder(p, MockModel(), registry)
    built = builder.build_layered(plan, base_seed=3)
    last = built[-1]
    new = builder.retake_bars(last.track_id, 0, 1)
    old_rec = p.recipe(p.take(last.take_id)["recipe_id"])
    rec = p.recipe(p.take(new)["recipe_id"])
    assert rec["prompt"] == old_rec["prompt"] and rec["lyrics"] == old_rec["lyrics"]
    assert rec["context_take_ids"] == old_rec["context_take_ids"]
    assert p.take(new)["label"] == "bar 1 retake"
    assert new not in p.stale_takes()


def test_retake_needs_audio_and_bars_inside_the_song(store, registry):
    p = store.create("song", bars=4)
    tid = p.add_track("keys", "keyboard")
    builder = StemBuilder(p, MockModel(), registry)
    with pytest.raises(ValueError, match="no audio"):
        builder.retake_bars(tid, 0, 1)
    with pytest.raises(ValueError, match="inside the song"):
        builder.retake_bars(tid, 2, 9)


# -- going back --------------------------------------------------------------------------
def test_go_back_restores_tracks_and_can_be_undone(song):
    p, tid, a, b = song
    before = p.save_state("Remove the track keys")
    p.update_track(tid, gain=0.5)
    p.delete_track(tid)
    assert p.tracks() == []
    undo = p.restore(before)
    t = p.track(tid)
    assert t["active_take_id"] == b and t["gain"] == 1.0
    assert p.history()[0]["id"] == undo and p.history()[0]["label"].startswith("Before going back")
    p.restore(undo)
    assert p.tracks() == []


def test_go_back_restores_the_plan_but_never_the_licence_mode(song):
    p, tid, a, b = song
    p.update(plan={"caption": "first"})
    hid = p.save_state("Edit the plan")
    p.update(plan={"caption": "second"}, mode="commercial")
    p.update(mode="experimental")
    p.update(mode="commercial")
    p.restore(hid)
    assert p.info()["plan"] == {"caption": "first"}
    assert p.info()["mode"] == "commercial"


def test_history_keeps_the_newest_fifty_and_drops_empty_requests(song):
    p, tid, a, b = song
    for i in range(HISTORY_KEEP + 5):
        p.save_state(f"request {i}")
    hist = p.history()
    assert len(hist) == HISTORY_KEEP
    assert hist[0]["label"] == f"request {HISTORY_KEEP + 4}"
    hid = p.save_state("nothing happens")
    assert p.drop_state_if_unchanged(hid) is True
    hid = p.save_state("something happens")
    p.update_track(tid, mute=1)
    assert p.drop_state_if_unchanged(hid) is False


def test_older_projects_gain_the_new_tables(store):
    p = store.create("old", bars=2)
    with sqlite3.connect(p.db_path) as c:
        c.execute("DROP TABLE history")
        c.execute("DROP TABLE audio_loudness")
    fresh = Project(p.folder)
    assert fresh.history() == []
    fresh.save_state("x")
    assert json.loads(json.dumps(fresh.history()))[0]["label"] == "x"
