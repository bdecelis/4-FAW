import numpy as np
import pytest


def test_create_and_grid(store):
    p = store.create("My Song!", "commercial", bpm=120, bars=4)
    assert p.id.startswith("my-song-")
    g = p.grid()
    assert g.seconds_per_bar == 2.0
    assert g.length == 8 * 48000
    assert store.list()[0]["name"] == "My Song!"
    assert store.open(p.id).info()["mode"] == "commercial"


def test_rejects_bad_values(store):
    with pytest.raises(ValueError):
        store.create("x", "sideways")
    with pytest.raises(ValueError):
        store.create("x", bpm=500)
    with pytest.raises(KeyError):
        store.open("../etc")


def test_takes_are_fitted_hashed_and_deduplicated(store):
    p = store.create("t", bpm=120, bars=1)
    tid = p.add_track("drums", "drums")
    x = np.full((1000, 2), 0.1, np.float32)
    a = p.add_take(tid, x)
    b = p.add_take(tid, x)
    ta, tb = p.take(a), p.take(b)
    assert ta["audio_hash"] == tb["audio_hash"]
    assert ta["length"] == p.grid().length
    assert len(list(p.audio_dir.iterdir())) == 1
    assert p.track(tid)["active_take_id"] == b
    assert len(p.peaks(ta["audio_hash"])) == 1000
    np.testing.assert_allclose(p.load_audio(ta["audio_hash"])[:1000], x, atol=1e-6)


def test_stale_marking(store):
    p = store.create("t", bpm=120, bars=1)
    d = p.add_track("drums", "drums")
    b = p.add_track("bass", "bass")
    d1 = p.add_take(d, np.zeros((10, 2)))
    r = p.add_recipe(task="lego", method="layered", model_id="mock-synth", prompt="bass", context_take_ids=[d1])
    p.add_take(b, np.ones((10, 2)) * 0.2, recipe_id=r)
    assert p.stale_takes() == {}
    p.add_take(d, np.ones((10, 2)) * 0.3)  # new drums take becomes active
    stale = p.stale_takes()
    assert list(stale.values()) == [[d1]]
    assert p.recipe(r)["context_hashes"] == [p.take(d1)["audio_hash"]]


def test_snapshot_and_models_in_use(store):
    p = store.create("t", bpm=120, bars=1)
    d = p.add_track("drums", "drums")
    r = p.add_recipe(task="lego", method="layered", model_id="yue", prompt="x")
    p.add_take(d, np.zeros((10, 2)), recipe_id=r)
    snap = p.snapshot()
    assert snap["tracks"][0]["takes"][0]["recipe"]["model_id"] == "yue"
    assert p.model_ids_in_use() == ["yue"]
