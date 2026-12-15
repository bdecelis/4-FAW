"""Adapter for the ACE-Step 1.5 REST API server.

ACE-Step runs in its own Python environment (it pins its own PyTorch and CUDA builds),
so the backend talks to it over HTTP instead of importing it:

    cd ACE-Step-1.5 && uv run acestep-api        # serves http://127.0.0.1:8001

Flow: POST /release_task -> poll POST /query_result -> GET /v1/audio?path=...
Field names follow docs/en/API.md in the ACE-Step 1.5 repository (checked 15 Dec 2026).
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from .. import audio as au
from ..config import Settings
from .base import GenRequest, GenResult, Progress

# Tasks that only the base model can run.
BASE_ONLY = {"lego", "extract", "complete"}
# Tasks where ACE-Step's own 5 Hz language model does not run.
NO_LM = {"cover", "repaint", "extract"}
MIN_DURATION_S = 10.0


class AceStepError(RuntimeError):
    pass


class AceStepModel:
    def __init__(self, settings: Settings, client: httpx.Client | None = None, poll_s: float = 2.0):
        self.s = settings
        headers = {"Authorization": f"Bearer {settings.acestep_api_key}"} if settings.acestep_api_key else {}
        self.client = client or httpx.Client(base_url=settings.acestep_url, timeout=60.0, headers=headers)
        if client is not None and settings.acestep_api_key:
            self.client.headers.update(headers)
        self.poll_s = poll_s

    # Which registry entry runs a task: lego/extract/complete need the base model.
    def model_id_for(self, task: str) -> str:
        return "acestep-1.5-base" if task in BASE_ONLY or self.prefer_base else "acestep-1.5-turbo"

    prefer_base = True  # the base model gives better quality for final takes; turbo for drafts

    def _server_model(self, task: str) -> str:
        return self.s.acestep_base_model if self.model_id_for(task) == "acestep-1.5-base" else self.s.acestep_turbo_model

    def check(self) -> dict[str, Any]:
        try:
            health = self.client.get("/health").json()
            models = self.client.get("/v1/models").json()
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "detail": f"Cannot reach ACE-Step at {self.s.acestep_url}: {e}"}
        return {"ok": True, "health": health, "models": models}

    def build_fields(self, req: GenRequest) -> dict[str, Any]:
        g = req.grid
        wants_vocals = req.track in ("vocals", "backing_vocals") or (req.task == "text2music" and bool(req.lyrics))
        fields: dict[str, Any] = {
            "task_type": req.task,
            "instruction": req.instruction,
            "prompt": req.caption,
            "lyrics": req.lyrics if (req.lyrics or wants_vocals) else "[Instrumental]",
            "bpm": int(round(g.bpm)),
            "key_scale": g.key,
            "time_signature": str(g.beats_per_bar),
            "audio_duration": max(MIN_DURATION_S, round(g.duration_s, 3)),
            "batch_size": 1,
            "audio_format": "wav",
            "model": self._server_model(req.task),
        }
        if req.seed is not None and req.seed >= 0:
            fields["use_random_seed"] = False
            fields["seed"] = int(req.seed)
        else:
            fields["use_random_seed"] = True
        if req.task == "cover":
            fields["audio_cover_strength"] = float(req.cover_strength)
        if req.repaint_s is not None:
            fields["repainting_start"], fields["repainting_end"] = req.repaint_s
        elif req.task in ("lego", "repaint"):
            fields["repainting_start"], fields["repainting_end"] = 0.0, -1
        fields.update(req.extra)
        return fields

    def generate(self, req: GenRequest, progress: Progress | None = None) -> GenResult:
        g = req.grid
        fields = self.build_fields(req)
        files = None
        if req.src_audio is not None:
            n = max(g.length, int(MIN_DURATION_S * g.sample_rate))
            wav = au.encode_wav(au.fit_length(req.src_audio, n), g.sample_rate)
            files = {"src_audio": ("src.wav", wav, "audio/wav")}
        data = {k: (json.dumps(v) if isinstance(v, (list, dict, bool)) else str(v)) for k, v in fields.items()}
        if progress:
            progress(0.02, f"ACE-Step {req.task}: submitting")
        r = self.client.post("/release_task", data=data, files=files)
        r.raise_for_status()
        body = r.json()
        payload = body.get("data", body)
        task_id = payload.get("task_id")
        if not task_id:
            raise AceStepError(f"ACE-Step did not return a task id: {body}")

        started = time.monotonic()
        result: dict[str, Any] | None = None
        while time.monotonic() - started < self.s.acestep_timeout_s:
            q = self.client.post("/query_result", json={"task_id_list": [task_id]})
            q.raise_for_status()
            items = q.json().get("data", [])
            item = next((i for i in items if i.get("task_id") == task_id), items[0] if items else None)
            if item and item.get("status") == 1:
                parsed = item.get("result")
                parsed = json.loads(parsed) if isinstance(parsed, str) else parsed
                result = parsed[0] if isinstance(parsed, list) else parsed
                break
            if item and item.get("status") == 2:
                raise AceStepError(f"ACE-Step task {task_id} failed: {item.get('result')}")
            if progress:
                elapsed = time.monotonic() - started
                progress(min(0.9, 0.05 + elapsed / 120), f"ACE-Step {req.task}: generating ({elapsed:.0f}s)")
            time.sleep(self.poll_s)
        if result is None:
            raise AceStepError(f"ACE-Step task {task_id} timed out after {self.s.acestep_timeout_s:.0f}s")

        file_url = result.get("file")
        if not file_url:
            raise AceStepError(f"ACE-Step result has no audio file: {result}")
        a = self.client.get(file_url)
        a.raise_for_status()
        audio = au.fit_length(au.read_audio(a.content, g.sample_rate), g.length)
        seed_val = str(result.get("seed_value", fields.get("seed", -1))).split(",")[0].strip()
        try:
            seed = int(seed_val)
        except ValueError:
            seed = -1
        if progress:
            progress(1.0, "done")
        return GenResult(
            audio=audio,
            seed=seed,
            model_id=self.model_id_for(req.task),
            settings={k: v for k, v in fields.items() if k != "lyrics"},
            info={"metas": result.get("metas"), "dit_model": result.get("dit_model"), "lm_model": result.get("lm_model")},
        )
