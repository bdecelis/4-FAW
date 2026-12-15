import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from faw import audio as au
from faw.api import create_app


@pytest.fixture
def client(mock_settings):
    app = create_app(mock_settings)
    with TestClient(app) as c:
        c.app_state = app.state
        yield c


def wait(client, job):
    return client.app_state.queue.wait(job["id"], timeout=60).to_dict()


def test_health_and_registry(client):
    h = client.get("/api/health").json()
    assert h["backend"] == "mock" and h["music_model"]["ok"]
    reg = client.get("/api/registry").json()
    yue = next(m for m in reg["models"] if m["id"] == "yue")
    assert yue["allowed"] == {"commercial": False, "experimental": True}


def test_plan_build_play_flow(client):
    snap = client.post("/api/projects", json={"name": "Demo", "mode": "commercial", "bpm": 90, "bars": 4}).json()
    pid = snap["project"]["id"]
    assert client.post(f"/api/projects/{pid}/build", json={}).status_code == 400  # no plan yet

    job = client.post(f"/api/projects/{pid}/plan", json={"description": "boom bap with rhodes and upright bass"}).json()
    assert wait(client, job)["status"] == "done"
    plan = client.get(f"/api/projects/{pid}").json()["project"]["plan"]
    assert plan["bpm"] == 90

    job = client.post(f"/api/projects/{pid}/build", json={"method": "layered", "seed": 3}).json()
    done = wait(client, job)
    assert done["status"] == "done", done["error"]
    snap = client.get(f"/api/projects/{pid}").json()
    assert len(snap["tracks"]) == len(plan["stems"])
    assert snap["licence_audit"] == []
    take = snap["tracks"][0]["takes"][0]
    r = client.get(f"/api/projects/{pid}/audio/{take['audio_hash']}")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    assert len(client.get(f"/api/projects/{pid}/audio/{take['audio_hash']}/peaks").json()) == 1000

    # Re-imagine the second stem; later stems become stale.
    tid = snap["tracks"][1]["id"]
    job = client.post(f"/api/projects/{pid}/tracks/{tid}/regenerate", json={"prompt": "walking bass"}).json()
    assert wait(client, job)["status"] == "done"
    snap = client.get(f"/api/projects/{pid}").json()
    assert len(snap["tracks"][1]["takes"]) == 2
    assert any(tk["stale"] for t in snap["tracks"][2:] for tk in t["takes"])

    # Grid is fixed once audio exists.
    bad = dict(plan, bpm=120)
    assert client.put(f"/api/projects/{pid}/plan", json=bad).status_code == 409


def test_hand_made_project_upload_and_mixer(client):
    pid = client.post("/api/projects", json={"name": "Hand made", "bpm": 120, "bars": 2}).json()["project"]["id"]
    snap = client.post(f"/api/projects/{pid}/tracks", json={"name": "loop", "role": "drums"}).json()
    tid = snap["tracks"][0]["id"]
    wav = au.encode_wav(np.full((44100, 1), 0.2, np.float32), 44100)
    r = client.post(f"/api/projects/{pid}/tracks/{tid}/upload", files={"file": ("loop.wav", io.BytesIO(wav), "audio/wav")})
    assert r.status_code == 200
    take = r.json()["tracks"][0]["takes"][0]
    assert take["label"] == "imported: loop.wav"
    assert take["length"] == 4 * 48000  # resampled and fitted to 2 bars at 120 BPM
    snap = client.patch(f"/api/projects/{pid}/tracks/{tid}", json={"gain": 0.5, "mute": True, "pan": -0.3}).json()
    t = snap["tracks"][0]
    assert t["gain"] == 0.5 and t["mute"] == 1 and t["pan"] == -0.3
    bad = client.post(f"/api/projects/{pid}/tracks/{tid}/upload", files={"file": ("x.wav", io.BytesIO(b"nope"), "audio/wav")})
    assert bad.status_code == 400
    assert client.delete(f"/api/projects/{pid}/tracks/{tid}").json()["tracks"] == []


def test_mode_switch_runs_licence_audit(client):
    pid = client.post("/api/projects", json={"name": "x", "mode": "experimental", "bars": 2}).json()["project"]["id"]
    p = client.app_state.store.open(pid)
    tid = p.add_track("vox", "vocals")
    rid = p.add_recipe(task="text2music", method="layered", model_id="yue", prompt="x")
    p.add_take(tid, np.zeros((10, 2)), recipe_id=rid)
    snap = client.patch(f"/api/projects/{pid}", json={"mode": "commercial"}).json()
    assert snap["licence_audit"] == ["yue"]


def test_bad_ids(client):
    assert client.get("/api/projects/nope").status_code == 404
    pid = client.post("/api/projects", json={"name": "x", "bars": 2}).json()["project"]["id"]
    assert client.get(f"/api/projects/{pid}/audio/not-a-hash").status_code == 400


def test_websocket_sends_job_events(client):
    pid = client.post("/api/projects", json={"name": "ws", "bars": 4}).json()["project"]["id"]
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "hello"
        job = client.post(f"/api/projects/{pid}/plan", json={"description": "techno with synth"}).json()
        statuses = set()
        while "done" not in statuses:
            ev = ws.receive_json()
            if ev["job"]["id"] == job["id"]:
                statuses.add(ev["job"]["status"])
        assert {"queued", "done"} <= statuses
