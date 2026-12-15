import numpy as np
import pytest

from faw.models.mock import MockModel
from faw.pipeline import StemBuilder
from faw.planner import rule_plan
from faw.registry import LicenceError


@pytest.fixture
def plan():
    return rule_plan("90 bpm boom bap with rhodes and upright bass", bars=4)


def test_layered_build_saves_recipes_with_context(store, registry, plan):
    p = store.create("song", "commercial", bpm=plan.bpm, key=plan.key, bars=plan.bars)
    built = StemBuilder(p, MockModel(), registry).build_layered(plan, base_seed=10)
    assert [b.name for b in built] == [s.name for s in plan.stems]
    first = p.recipe(p.take(built[0].take_id)["recipe_id"])
    assert first["task"] == "lego" and first["context_take_ids"] == []
    assert first["settings"]["seed_option"] == "lego_silence"
    last = p.recipe(p.take(built[-1].take_id)["recipe_id"])
    assert last["context_take_ids"] == [b.take_id for b in built[:-1]]
    assert last["seed"] == 10 + len(built) - 1
    assert last["instruction"].startswith("Generate the")
    assert p.info()["plan"]["stems"][0]["name"] == plan.stems[0].name


def test_seed_option_text2music(store, registry, plan):
    p = store.create("song", bpm=plan.bpm, bars=plan.bars)
    built = StemBuilder(p, MockModel(), registry).build_layered(plan, seed_option="text2music")
    first = p.recipe(p.take(built[0].take_id)["recipe_id"])
    assert first["task"] == "text2music"
    assert first["settings"]["caption"].startswith(plan.stems[0].prompt)


def test_regenerate_makes_new_take_and_marks_dependants_stale(store, registry, plan):
    p = store.create("song", bpm=plan.bpm, bars=plan.bars)
    b = StemBuilder(p, MockModel(), registry)
    built = b.build_layered(plan)
    bass = next(x for x in built if x.name == "bass")
    new_take = b.regenerate(bass.track_id, prompt="walking bass", seed=99)
    assert new_take != bass.take_id
    tk = p.take(new_take)
    assert tk["parent_take_id"] == bass.take_id
    rec = p.recipe(tk["recipe_id"])
    assert rec["prompt"] == "walking bass" and rec["seed"] == 99
    assert rec["context_take_ids"] == [built[0].take_id]
    stale = p.stale_takes()
    later = {x.take_id for x in built[2:]}
    assert later == set(stale)
    assert len(p.takes(bass.track_id)) == 2


def test_fallback_path(store, registry, plan):
    p = store.create("song", bpm=plan.bpm, bars=plan.bars)
    built = StemBuilder(p, MockModel(), registry).build_fallback(plan, cover_strength=0.9)
    mix = next(t for t in p.tracks() if t["role"] == "mix")
    assert mix["mute"] == 1
    for b in built:
        cover = p.take(b.take_id)
        ex = p.take(b.extra_take_ids["extracted"])
        assert cover["parent_take_id"] == ex["id"]
        assert p.recipe(cover["recipe_id"])["task"] == "cover"
        assert p.recipe(ex["recipe_id"])["task"] == "extract"
        assert p.track(b.track_id)["active_take_id"] == b.take_id


class NonCommercialModel(MockModel):
    MODEL_ID = "yue"

    def model_id_for(self, task):
        return "yue"


def test_licence_mode_blocks_models(store, registry, plan):
    p = store.create("song", "commercial", bpm=plan.bpm, bars=plan.bars)
    with pytest.raises(LicenceError, match="non-commercial"):
        StemBuilder(p, NonCommercialModel(), registry).build_layered(plan, seed_option="text2music")
    assert p.tracks() == []  # nothing was generated
    p2 = store.create("song", "experimental", bpm=plan.bpm, bars=plan.bars)
    built = StemBuilder(p2, NonCommercialModel(), registry).make_stem(plan.stems[0], plan, seed_option="text2music")
    assert p2.recipe(p2.take(built.take_id)["recipe_id"])["model_id"] == "yue"


def test_stems_are_grid_length(store, registry, plan):
    p = store.create("song", bpm=plan.bpm, bars=plan.bars)
    built = StemBuilder(p, MockModel(), registry).build_layered(plan)
    for b in built:
        x = p.load_audio(p.take(b.take_id)["audio_hash"])
        assert x.shape == (p.grid().length, 2)
        assert np.abs(x).max() > 0
