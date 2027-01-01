"""The flow editor's backend: catalogue, checks, presets, cache keys, the runner and the API."""

import json

import pytest
from fastapi.testclient import TestClient

from faw.api import create_app
from faw.flow import CATALOG, Flow, FlowError, FlowFiles, catalog_json, check_flow, node_keys, preset, presets, topo_order
from faw.flow_runner import FlowRunner
from faw.models.mock import MockModel


def _messages(problems):
    return [p.message for p in problems]


def test_catalog_lists_ports_steps_and_licence_tiers(registry):
    cat = catalog_json(registry)
    assert set(cat["port_types"]) == {"lyrics", "midi", "mix", "stem", "stems"}
    steps = {s["type"]: s for s in cat["steps"]}
    assert {"write_song", "render_guides", "flash_song", "separate_vocal", "carve_instruments", "cover_stems", "timing_cleanup", "mix"} <= set(steps)
    carve = {m["id"]: m for m in steps["carve_instruments"]["models"]}
    # DeFormer is non-commercial: greyed out outside experimental mode.
    assert carve["deformer"]["allowed"] == {"commercial": False, "experimental": True}
    assert carve["acestep-1.5-base"]["allowed"]["commercial"] is True
    cover = {o["name"]: o for o in steps["cover_stems"]["options"]}
    assert cover["strength"]["min"] == 0 and cover["strength"]["max"] == 1


def test_presets_are_valid_in_commercial_mode(registry):
    ids = [p["id"] for p in presets()]
    assert ids == ["m1c-flash-song", "m1c-guide-cover", "stem-fission", "groova-stem-fission"]
    experimental = {p["id"] for p in presets() if p.get("experimental")}
    assert experimental == {"groova-stem-fission"}
    for pid in ids:
        assert check_flow(preset(pid), registry, "experimental") == []
        if pid not in experimental:
            assert check_flow(preset(pid), registry, "commercial") == []


def test_wrong_port_types_and_missing_inputs_are_reported(registry):
    f = preset("m1c-flash-song")
    # Wire the MIDI master into the vocal separator's mix input.
    f.edges = [e for e in f.edges if not (e.target == "vocal" and e.target_port == "mix")]
    f.edges.append(f.edges[0].model_copy(update={"source": "song", "source_port": "midi", "target": "vocal", "target_port": "mix", "id": "bad"}))
    msgs = _messages(check_flow(f, registry, "commercial"))
    assert any("takes Mix, not MIDI master" in m for m in msgs)
    f.edges = [e for e in f.edges if e.id != "bad"]
    msgs = _messages(check_flow(f, registry, "commercial"))
    assert any("connect its Mix input" in m for m in msgs)


def test_two_wires_into_one_input_and_loops(registry):
    f = preset("m1c-flash-song")
    dup = next(e for e in f.edges if e.target == "carve" and e.target_port == "mix").model_copy(update={"id": "dup", "source": "flash", "source_port": "song"})
    f.edges.append(dup)
    assert any("two wires" in m for m in _messages(check_flow(f, registry, "commercial")))
    loop = Flow.model_validate(
        {
            "nodes": [{"id": "a", "type": "timing_cleanup"}, {"id": "b", "type": "timing_cleanup"}],
            "edges": [
                {"source": "a", "source_port": "stems", "target": "b", "target_port": "stems"},
                {"source": "b", "source_port": "stems", "target": "a", "target_port": "stems"},
            ],
        }
    )
    with pytest.raises(FlowError):
        topo_order(loop)
    assert any("loop" in m for m in _messages(check_flow(loop, registry, "commercial")))


def test_non_commercial_model_needs_experimental_mode(registry):
    f = preset("m1c-flash-song")
    f.node("carve").model = "deformer"
    msgs = _messages(check_flow(f, registry, "commercial"))
    assert any("non-commercial" in m and "experimental" in m for m in msgs)
    assert check_flow(f, registry, "experimental") == []


def test_model_must_fit_the_step_and_options_are_checked(registry):
    f = preset("m1c-guide-cover")
    f.node("cover").model = "ace-music-v1-flash"
    f.node("cover").options["strength"] = 1.5
    msgs = _messages(check_flow(f, registry, "commercial"))
    assert any("can't run with" in m for m in msgs)
    assert any("at most 1" in m for m in msgs)


def test_keys_change_only_from_the_edited_step_on():
    f = preset("m1c-guide-cover")
    before = node_keys(f)
    f.node("cover").options["strength"] = 0.5
    after = node_keys(f)
    changed = {n for n in before if before[n] != after[n]}
    assert changed == {"cover", "clean", "mix"}
    # Moving a node on the screen changes nothing.
    f.node("song").position = {"x": 999, "y": 1}
    assert node_keys(f) == after
    # Mock and real results never mix.
    assert node_keys(f, backend="mock") != after


def test_flow_files_save_list_load(tmp_path):
    files = FlowFiles(tmp_path)
    f = preset("m1c-flash-song")
    f.name = "My flow!"
    slug = files.save(f)
    assert slug == "my-flow"
    assert files.list()[0]["name"] == "My flow!"
    assert files.load("my-flow").model_dump() == f.model_dump()
    assert files.delete("my-flow") and files.list() == []


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """Both presets run once in mock mode (shared, since a run takes a few seconds)."""
    from faw.config import Settings
    from faw.registry import Registry

    root = tmp_path_factory.mktemp("flows")
    runner = FlowRunner(Settings(data_dir=root, backend="mock"), Registry.load())
    first = runner.run(preset("m1c-flash-song"), "commercial")
    second = runner.run(preset("m1c-guide-cover"), "commercial")
    return runner, first, second


def test_runner_runs_a_preset_end_to_end(ran):
    runner, first, _ = ran
    assert first["failed"] == []
    assert set(first["ran"]) == {n.id for n in preset("m1c-flash-song").nodes}
    mix = first["nodes"]["mix"]["outputs"]["mix"][0]["url"]
    assert (runner.cache.root / mix).is_file()
    stems = first["nodes"]["clean"]["outputs"]["stems"]
    assert len(stems) >= 3
    song = runner.cache.load(first["nodes"]["song"]["key"], "midi")
    assert song.score.lyrics and song.midi_path.is_file()


def test_second_preset_reuses_the_shared_steps(ran):
    _, _, second = ran
    # Lyrics, the MIDI master, Flash and the vocal are the same in both presets.
    assert {"lyrics", "song", "flash", "vocal"} <= set(second["reused"])
    assert {"guides", "cover", "clean", "mix"} <= set(second["ran"])


def test_changing_one_step_reruns_only_what_follows(ran):
    runner, _, _ = ran
    f = preset("m1c-guide-cover")
    assert runner.run(f, "commercial")["ran"] == []
    f.node("mix").options["vocal_db"] = -3
    res = runner.run(f, "commercial")
    assert res["ran"] == ["mix"]
    res = runner.run(f, "commercial", force={"cover"})
    assert set(res["ran"]) == {"cover", "clean", "mix"}


def test_a_failed_step_skips_only_what_follows(ran):
    runner, _, _ = ran
    f = preset("m1c-flash-song")
    f.node("flash").options["reuse_wav"] = "/no/such/file.wav"
    res = runner.run(f, "commercial")
    assert res["nodes"]["flash"]["status"] == "failed"
    assert "No Flash song" in res["nodes"]["flash"]["error"]
    assert res["nodes"]["mix"]["status"] == "skipped"
    assert res["nodes"]["song"]["status"] == "reused"


def test_preview_shows_kept_and_new_steps(ran):
    runner, _, _ = ran
    f = preset("m1c-flash-song")
    f.node("clean").options["gate"] = False
    prev = runner.preview(f, "commercial")
    assert prev["problems"] == []
    assert prev["nodes"]["carve"]["cached"] is True
    assert prev["nodes"]["clean"]["cached"] is False and prev["nodes"]["mix"]["cached"] is False


def test_ace_step_vocal_extract_needs_the_midi_master(ran):
    runner, _, _ = ran
    f = preset("m1c-flash-song")
    f.node("vocal").model = "acestep-1.5-base"
    f.edges = [e for e in f.edges if not (e.target == "vocal" and e.target_port == "midi")]
    res = runner.run(f, "commercial")
    assert res["nodes"]["vocal"]["status"] == "failed"
    assert "connect the MIDI master" in res["nodes"]["vocal"]["error"]


def test_every_step_type_has_a_runner():
    for t in CATALOG:
        assert hasattr(FlowRunner, f"_step_{t}"), t


def test_flow_api(mock_settings, tmp_path):
    app = create_app(mock_settings, model=MockModel())
    c = TestClient(app)
    cat = c.get("/api/flows/catalog").json()
    assert cat["backend"] == "mock" and len(cat["steps"]) == len(CATALOG)
    flow = c.get("/api/flows/presets").json()[0]["flow"]
    pid = c.post("/api/projects", json={"name": "Flows", "mode": "commercial"}).json()["project"]["id"]

    # Check, save, list and load.
    chk = c.post("/api/flows/check", json={"flow": flow, "mode": "commercial"}).json()
    assert chk["problems"] == [] and chk["order"][0] == "lyrics"
    saved = c.put(f"/api/projects/{pid}/flows", json=flow).json()
    assert saved["slug"] == "flash-song-carved"
    assert c.get(f"/api/projects/{pid}/flows").json()[0]["name"] == "Flash song, carved"
    assert c.get(f"/api/projects/{pid}/flows/flash-song-carved").json()["nodes"] == flow["nodes"]

    # Run it as a job and read the steps' results.
    job = c.post(f"/api/projects/{pid}/flows/run", json={"flow": flow}).json()
    done = app.state.queue.wait(job["id"], timeout=300)
    assert done.status == "done", done.error
    status = c.get(f"/api/flows/runs/{job['id']}").json()
    assert status["nodes"]["mix"]["status"] == "ran"
    url = status["nodes"]["mix"]["outputs"]["mix"][0]["url"]
    r = c.get(f"/api/flows/results/{url}")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    assert c.get("/api/flows/results/../../etc/passwd").status_code == 404

    # A non-commercial model in a commercial project is refused before it queues.
    bad = json.loads(json.dumps(flow))
    next(n for n in bad["nodes"] if n["id"] == "carve")["model"] = "deformer"
    r = c.post(f"/api/projects/{pid}/flows/run", json={"flow": bad})
    assert r.status_code == 400 and "non-commercial" in json.dumps(r.json())
    assert c.delete(f"/api/projects/{pid}/flows/flash-song-carved").json() == []
