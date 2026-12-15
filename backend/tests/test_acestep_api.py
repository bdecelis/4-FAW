import json

import httpx
import numpy as np
import pytest

from faw import audio as au
from faw.config import Settings
from faw.models.acestep_api import AceStepError, AceStepModel
from faw.models.base import GenRequest


def fake_server(grid, *, fail=False):
    state = {"polls": 0, "release": None}
    wav = au.encode_wav(np.full((int(grid.duration_s * grid.sample_rate) + 500, 2), 0.25, np.float32), grid.sample_rate)

    def handler(request: httpx.Request):
        if request.url.path == "/release_task":
            state["release"] = request
            return httpx.Response(200, json={"data": {"task_id": "t1", "status": "queued", "queue_position": 1}})
        if request.url.path == "/query_result":
            state["polls"] += 1
            if state["polls"] < 2:
                return httpx.Response(200, json={"data": [{"task_id": "t1", "status": 0, "result": "[]"}]})
            if fail:
                return httpx.Response(200, json={"data": [{"task_id": "t1", "status": 2, "result": "out of memory"}]})
            result = [{"file": "/v1/audio?path=%2Ftmp%2Fa.wav", "seed_value": "777,888", "metas": {"bpm": 120}, "dit_model": "acestep-v15-base"}]
            return httpx.Response(200, json={"data": [{"task_id": "t1", "status": 1, "result": json.dumps(result)}]})
        if request.url.path == "/v1/audio":
            return httpx.Response(200, content=wav)
        return httpx.Response(404)

    return state, handler


def make_model(handler, key=""):
    s = Settings(backend="real", acestep_api_key=key)
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ace")
    return AceStepModel(s, client=client, poll_s=0)


def form_fields(request: httpx.Request) -> dict[str, str]:
    body = request.read().decode("latin-1")
    out = {}
    for part in body.split("--")[1:]:
        if 'name="' in part and "filename=" not in part:
            name = part.split('name="')[1].split('"')[0]
            out[name] = part.split("\r\n\r\n", 1)[1].rsplit("\r\n", 1)[0]
    return out


def test_lego_request_and_result(grid):
    state, handler = fake_server(grid)
    m = make_model(handler, key="secret")
    req = GenRequest("lego", "upright bass", grid, track="bass", src_audio=np.zeros((10, 2)), seed=5)
    res = m.generate(req)
    sent = state["release"]
    fields = form_fields(sent)
    assert sent.headers["authorization"] == "Bearer secret"
    assert b'name="src_audio"' in sent.read()
    assert fields["task_type"] == "lego"
    assert fields["instruction"] == "Generate the bass track based on the audio context:"
    assert fields["model"] == "acestep-v15-base"
    assert fields["lyrics"] == "[Instrumental]"
    assert fields["bpm"] == "120" and fields["key_scale"] == "A minor" and fields["time_signature"] == "4"
    assert fields["use_random_seed"] == "false" and fields["seed"] == "5"
    assert float(fields["audio_duration"]) == 10.0  # 8 s song raised to ACE-Step's 10 s minimum
    assert res.seed == 777
    assert res.model_id == "acestep-1.5-base"
    assert res.audio.shape == (grid.length, 2)  # trimmed back to the grid


def test_vocals_keep_lyrics(grid):
    state, handler = fake_server(grid)
    m = make_model(handler)
    m.generate(GenRequest("lego", "lead vocal", grid, track="vocals", src_audio=np.zeros((10, 2)), lyrics="hello world"))
    assert form_fields(state["release"])["lyrics"] == "hello world"


def test_failed_task_raises(grid):
    _, handler = fake_server(grid, fail=True)
    with pytest.raises(AceStepError, match="out of memory"):
        make_model(handler).generate(GenRequest("text2music", "x", grid))


def test_requests_need_source_audio(grid):
    with pytest.raises(ValueError):
        GenRequest("extract", "x", grid, track="drums")
    with pytest.raises(ValueError):
        GenRequest("lego", "x", grid, track="kazoo", src_audio=np.zeros((1, 2)))
