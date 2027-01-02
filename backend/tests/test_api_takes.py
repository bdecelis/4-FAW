"""API for comps, bar retakes and going back."""

import pytest
from fastapi.testclient import TestClient

from faw.api import create_app


@pytest.fixture
def client(mock_settings):
    app = create_app(mock_settings)
    with TestClient(app) as c:
        c.app_state = app.state
        yield c


def wait(client, job):
    return client.app_state.queue.wait(job["id"], timeout=60).to_dict()


@pytest.fixture
def built(client):
    snap = client.post("/api/projects", json={"name": "Takes", "mode": "commercial", "bpm": 90, "bars": 4}).json()
    pid = snap["project"]["id"]
    assert wait(client, client.post(f"/api/projects/{pid}/plan", json={"description": "boom bap with rhodes"}).json())["status"] == "done"
    assert wait(client, client.post(f"/api/projects/{pid}/build", json={"seed": 1}).json())["status"] == "done"
    return pid


def test_history_records_requests_and_goes_back(client, built):
    pid = built
    labels = [h["label"] for h in client.get(f"/api/projects/{pid}/history").json()]
    assert labels == ["Build stems", "Plan the arrangement"]
    before_build = client.get(f"/api/projects/{pid}/history").json()[0]["id"]
    snap = client.post(f"/api/projects/{pid}/history/{before_build}/restore").json()
    assert snap["tracks"] == []
    assert client.get(f"/api/projects/{pid}/history").json()[0]["label"].startswith("Before going back")
    assert client.post(f"/api/projects/{pid}/history/hist_nope/restore").status_code == 404


def test_retake_and_comp(client, built):
    pid = built
    snap = client.get(f"/api/projects/{pid}").json()
    track = snap["tracks"][0]
    first = track["active_take_id"]
    assert client.post(f"/api/projects/{pid}/tracks/{track['id']}/retake", json={"start_bar": 3, "end_bar": 9}).status_code == 400
    job = client.post(f"/api/projects/{pid}/tracks/{track['id']}/retake", json={"start_bar": 1, "end_bar": 3, "seed": 4}).json()
    assert wait(client, job)["status"] == "done"
    snap = client.get(f"/api/projects/{pid}").json()
    track = snap["tracks"][0]
    second = track["active_take_id"]
    assert second != first and all("match_db" in tk for tk in track["takes"])

    bad = client.post(f"/api/projects/{pid}/tracks/{track['id']}/comp", json={"bar_takes": [first]})
    assert bad.status_code == 400
    snap = client.post(f"/api/projects/{pid}/tracks/{track['id']}/comp", json={"bar_takes": [first, second, second, first]}).json()
    track = snap["tracks"][0]
    comp = next(tk for tk in track["takes"] if tk["id"] == track["active_take_id"])
    assert comp["label"] == "comp" and comp["recipe"]["model_id"] == "faw-edit"
    assert snap["licence_audit"] == []
    labels = [h["label"] for h in client.get(f"/api/projects/{pid}/history").json()]
    assert labels[:2] == [f"Comp of {track['name']}", f"Retake bars 2-3 of {track['name']}"]
