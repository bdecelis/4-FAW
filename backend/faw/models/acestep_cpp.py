"""ACE-Step 1.5 in C++: acestep.cpp's ace-server (https://github.com/betweentwomidnights/acestep.cpp).

acestep.cpp (MIT) runs ACE-Step 1.5 natively from GGUF models, with no Python, and
serves it over HTTP (`ace-server --models DIR --port 8085`). Its API differs from the
Python server's, so this adapter speaks it:

- POST /lm (JSON request) -> job id. The language model writes the audio codes for
  text2music, filling in any metadata left empty.
- POST /synth -> job id. JSON for text2music (with the codes); multipart with a
  "request" part and an "audio" part for cover, repaint, lego, extract and complete.
- GET /job?id=N polls ("running", "done", "failed"); GET /job?id=N&result=1 fetches the
  result: JSON for /lm, multipart/mixed (audio part + latent part) for /synth.

Lego, extract and complete need the base DiT (FAW_ACESTEP_CPP_BASE); text2music, cover
and repaint use it too unless the turbo model is preferred, as for the Python server.
The models are the same ACE-Step 1.5 weights (MIT) in GGUF form, so the registry ids
are the same.
"""

from __future__ import annotations

import json
import os
import time
from email.parser import BytesParser
from email.policy import default as email_policy
from pathlib import Path
from typing import Any

import httpx

from .. import audio as au
from ..config import Settings
from .acestep_api import BASE_ONLY, MIN_DURATION_S, AceStepError
from .base import GenRequest, GenResult, Progress

EXE = "ace-server.exe" if os.name == "nt" else "ace-server"
# The GGUFs the adapter needs: a VAE, the text encoder, a 5 Hz language model, and the DiTs.
MODEL_PATTERNS = {"vae": "vae-*.gguf", "text encoder": "Qwen3-Embedding-*.gguf", "language model": "acestep-5Hz-lm-*.gguf"}


def exe_path(settings: Settings) -> Path | None:
    if not settings.acestep_cpp_dir:
        return None
    root = Path(settings.acestep_cpp_dir)
    for p in (root / EXE, root / "bin" / EXE, root / "build" / EXE, root / "build" / "bin" / EXE, root / "build" / "Release" / EXE):
        if p.is_file():
            return p
    return None


def missing_models(settings: Settings) -> list[str]:
    models = settings.acestep_cpp_models_path()
    miss = [what for what, pattern in MODEL_PATTERNS.items() if not any(models.glob(pattern))]
    if not (models / f"{settings.acestep_cpp_base}.gguf").is_file():
        miss.append(f"{settings.acestep_cpp_base}.gguf (base DiT)")
    return miss


def cpp_ready(settings: Settings) -> bool:
    return exe_path(settings) is not None and not missing_models(settings)


def split_multipart(content_type: str, body: bytes) -> list[tuple[str, bytes]]:
    """(content type, payload) of each part of a multipart body."""
    msg = BytesParser(policy=email_policy).parsebytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body)
    return [(part.get_content_type(), part.get_payload(decode=True) or b"") for part in msg.iter_parts()]


class AceStepCppModel:
    ENGINE = "cpp"
    prefer_base = True  # as the Python adapter: base for final takes

    def __init__(self, settings: Settings, client: httpx.Client | None = None, poll_s: float = 1.0):
        self.s = settings
        self.client = client or httpx.Client(base_url=settings.acestep_cpp_url, timeout=120.0)
        self.poll_s = poll_s

    def model_id_for(self, task: str) -> str:
        return "acestep-1.5-base" if task in BASE_ONLY or self.prefer_base else "acestep-1.5-turbo"

    def _synth_model(self, task: str) -> str:
        return self.s.acestep_cpp_base if self.model_id_for(task) == "acestep-1.5-base" else self.s.acestep_cpp_turbo

    def check(self) -> dict[str, Any]:
        try:
            health = self.client.get("/health").json()
            props = self.client.get("/props").json()
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "engine": self.ENGINE, "detail": f"Cannot reach acestep.cpp's ace-server at {self.s.acestep_cpp_url}: {e}"}
        dits = (props.get("models") or {}).get("dit") or []
        out = {"ok": True, "engine": self.ENGINE, "health": health, "models": props.get("models")}
        if dits and not any(self.s.acestep_cpp_base in d for d in dits):
            out.update(ok=False, detail=f"ace-server has no {self.s.acestep_cpp_base} DiT, which lego, extract and complete need (it has {', '.join(dits)}).")
        return out

    def build_request(self, req: GenRequest) -> dict[str, Any]:
        g = req.grid
        wants_vocals = req.track in ("vocals", "backing_vocals") or (req.task == "text2music" and bool(req.lyrics))
        body: dict[str, Any] = {
            "task_type": req.task,
            "caption": req.caption,
            "lyrics": req.lyrics if (req.lyrics or wants_vocals) else "[Instrumental]",
            "bpm": int(round(g.bpm)),
            "keyscale": g.key,
            "timesignature": str(g.beats_per_bar),
            "duration": max(MIN_DURATION_S, round(g.duration_s, 3)),
            "seed": int(req.seed) if req.seed is not None and req.seed >= 0 else -1,
            "output_format": "wav24",
            "synth_model": self._synth_model(req.task),
        }
        if req.track:
            body["track"] = req.track
        if wants_vocals and req.lyrics:
            body["vocal_language"] = "en"
        if req.task == "cover":
            body["audio_cover_strength"] = float(req.cover_strength)
        if req.repaint_s is not None:
            body["repainting_start"], body["repainting_end"] = req.repaint_s
        if self.model_id_for(req.task) == "acestep-1.5-base":
            # The base DiT's settings, as acestep.cpp's own lego example uses them.
            body.update(inference_steps=50, guidance_scale=1.0, shift=1.0)
        body.update({k: v for k, v in req.extra.items() if k not in ("model",)})
        return body

    def _job(self, job_id: str, what: str, progress: Progress | None) -> httpx.Response:
        started = time.monotonic()
        while True:
            q = self.client.get("/job", params={"id": job_id})
            q.raise_for_status()
            st = q.json()
            status = st.get("status")
            if status == "done":
                r = self.client.get("/job", params={"id": job_id, "result": 1})
                r.raise_for_status()
                return r
            if status in ("failed", "cancelled"):
                raise AceStepError(f"acestep.cpp {what} {status}: {st.get('error', '')}")
            el = time.monotonic() - started
            if el > self.s.acestep_timeout_s:
                self.client.post("/job", params={"id": job_id, "cancel": 1})
                raise AceStepError(f"acestep.cpp {what} timed out after {self.s.acestep_timeout_s:.0f}s")
            if progress:
                p = st.get("progress") or {}
                stage = f" {p.get('stage')} {p.get('step', '')}/{p.get('total', '')}" if p else ""
                progress(min(0.9, 0.05 + el / 120), f"ACE-Step (C++) {what}:{stage} ({el:.0f}s)")
            time.sleep(self.poll_s)

    def _submit(self, path: str, **kw: Any) -> str:
        r = self.client.post(path, **kw)
        if r.status_code >= 400:
            raise AceStepError(f"acestep.cpp {path} refused the request ({r.status_code}): {r.text[:300]}")
        job = r.json().get("id")
        if job is None:
            raise AceStepError(f"acestep.cpp {path} returned no job id: {r.text[:300]}")
        return str(job)

    def generate(self, req: GenRequest, progress: Progress | None = None) -> GenResult:
        g = req.grid
        body = self.build_request(req)
        if progress:
            progress(0.02, f"ACE-Step (C++) {req.task}: submitting")
        if req.src_audio is None:
            # text2music: the language model writes the codes, then the DiT renders them.
            lm = self._job(self._submit("/lm", json=body), "lm", progress).json()
            enriched = lm[0] if isinstance(lm, list) else lm
            enriched = {**enriched, "output_format": body["output_format"], "synth_model": body["synth_model"], "seed": body["seed"]}
            res = self._job(self._submit("/synth", json=enriched), "synth", progress)
        else:
            n = max(g.length, int(MIN_DURATION_S * g.sample_rate))
            wav = au.encode_wav(au.fit_length(req.src_audio, n), g.sample_rate)
            files = {"request": ("request.json", json.dumps(body), "application/json"), "audio": ("src.wav", wav, "audio/wav")}
            res = self._job(self._submit("/synth", files=files), "synth", progress)
        parts = split_multipart(res.headers.get("content-type", ""), res.content)
        audio_bytes = next((data for ctype, data in parts if ctype.startswith("audio/")), None)
        if audio_bytes is None:
            raise AceStepError(f"acestep.cpp's result has no audio (parts: {[c for c, _ in parts]})")
        audio = au.fit_length(au.read_audio(audio_bytes, g.sample_rate), g.length)
        if progress:
            progress(1.0, "done")
        return GenResult(
            audio=audio,
            seed=body["seed"],
            model_id=self.model_id_for(req.task),
            settings={k: v for k, v in body.items() if k != "lyrics"},
            info={"engine": self.ENGINE, "synth_model": body["synth_model"]},
        )


class FallbackMusicModel:
    """acestep.cpp first; if its server can't be reached or a job fails, the Python server."""

    def __init__(self, primary: Any, fallback: Any):
        self.primary = primary
        self.fallback = fallback
        self.prefer_base = True

    def model_id_for(self, task: str) -> str:
        return self.primary.model_id_for(task)

    def check(self) -> dict[str, Any]:
        res = self.primary.check()
        if res.get("ok"):
            return res
        other = self.fallback.check()
        if other.get("ok"):
            other["detail"] = f"acestep.cpp isn't answering ({res.get('detail', '')}), so the Python ACE-Step server is used."
        return other

    def generate(self, req: GenRequest, progress: Progress | None = None) -> GenResult:
        try:
            return self.primary.generate(req, progress)
        except (AceStepError, httpx.HTTPError) as e:
            if not self.fallback.check().get("ok"):
                raise
            if progress:
                progress(0.03, "ACE-Step (C++) failed, using the Python ACE-Step server")
            res = self.fallback.generate(req, progress)
            res.info["engine_fallback"] = f"acestep.cpp failed ({str(e)[:300]}), so the Python server ran this"
            return res
