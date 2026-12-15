import json

import httpx
import pytest
from pydantic import ValidationError

from faw.config import Settings
from faw.planner import ArrangementPlan, Planner, rule_plan

GOOD = {
    "caption": "dusty boom bap",
    "bpm": 70,
    "key": "D minor",
    "beats_per_bar": 4,
    "bars": 99,
    "sections": [{"name": "main", "start_bar": 0, "bars": 8}],
    "stems": [
        {"name": "drums", "track": "drums", "prompt": "boom bap kit", "listens_to": []},
        {"name": "bass", "track": "bass", "prompt": "upright bass", "listens_to": ["drums"]},
        {"name": "keys", "track": "keyboard", "prompt": "rhodes", "listens_to": ["drums", "bass"]},
    ],
}


def test_rule_plan_reads_description():
    plan = rule_plan("dusty 90 bpm boom bap in F# minor with Rhodes and upright bass", bars=8)
    assert plan.bpm == 90
    assert plan.key == "F# minor"
    tracks = [s.track for s in plan.stems]
    assert tracks[0] == "drums" and "bass" in tracks and "keyboard" in tracks
    assert plan.stems[0].listens_to == []
    assert plan.stems[-1].listens_to == [s.name for s in plan.stems[:-1]]


def test_rule_plan_adds_vocals_when_lyrics_given():
    plan = rule_plan("lofi beat", lyrics="la la")
    voc = [s for s in plan.stems if s.track == "vocals"]
    assert voc and voc[0].lyrics == "la la"
    assert plan.stems[-1].track == "vocals"


def test_plan_rejects_listening_to_later_stems():
    bad = dict(GOOD, description="x")
    bad["stems"] = [GOOD["stems"][1], GOOD["stems"][0]]
    with pytest.raises(ValidationError, match="not earlier stems"):
        ArrangementPlan.model_validate(bad)


def test_plan_rejects_unknown_track():
    bad = json.loads(json.dumps(GOOD))
    bad["description"] = "x"
    bad["stems"][0]["track"] = "kazoo"
    with pytest.raises(ValidationError):
        ArrangementPlan.model_validate(bad)


def _planner(handler, provider="ollama"):
    s = Settings(backend="real", llm_provider=provider, llm_model="gpt-oss:20b")
    return Planner(s, client=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://llm"))


def test_llm_plan_via_ollama_keeps_user_grid():
    seen = {}

    def handler(request):
        body = json.loads(request.content)
        seen.update(body)
        return httpx.Response(200, json={"message": {"content": json.dumps(GOOD)}})

    plan = _planner(handler).plan("boom bap", bpm=90, key="C minor", bars=8)
    assert seen["keep_alive"] == 0 and seen["format"] == "json"
    assert plan.bpm == 90 and plan.key == "C minor" and plan.bars == 8  # user's values win
    assert plan.source == "gpt-oss-20b"
    assert [s.name for s in plan.stems] == ["drums", "bass", "keys"]


def test_llm_plan_retries_after_invalid_reply():
    replies = iter(["not json at all", "```json\n" + json.dumps(GOOD) + "\n```"])

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": next(replies)}}]})

    plan = _planner(handler, provider="openai").plan("boom bap", bars=8)
    assert plan.source == "gpt-oss-20b"


def test_llm_unreachable_falls_back_to_rules():
    def handler(request):
        raise httpx.ConnectError("refused")

    plan = _planner(handler).plan("boom bap with bass", bars=8)
    assert plan.source == "rule-planner"
    assert "unreachable" in plan.notes
