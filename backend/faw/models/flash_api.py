"""Adapter for ACE Music V1 Flash's local service (and the choice of Flash engine).

Without the ACE Music app or service, 4-FAW can run Flash itself: see flash_local.py.

Flash runs as its own service (`acemusic service start`, or the desktop app), on
http://127.0.0.1:23765 by default. It renders a whole mixed song; given an ABC score
in the `score` field, it follows that score's melody, chords, tempo, key and metre.

Flow: POST /api/sessions -> poll GET /api/sessions/{id} until status is "complete"
-> GET /api/sessions/{id}/wav. Field names follow docs/API.md in the
ACE-Music-V1-Flash repository (read 15 Dec 2026); not yet checked against a live service.

Licence: the weights are under the ACE Music v1 Flash Community License (see the
registry entry "ace-music-v1-flash"). Fine for personal tests; a shared or sold music
app needs a separate written licence from ACE Music.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from .. import audio as au
from ..config import Settings
from ..project_store import Grid
from .base import GenResult, Progress

MODEL_ID = "ace-music-v1-flash"
DONE = "complete"
FAILED = {"failed", "stopped"}


class FlashError(RuntimeError):
    pass


def unreachable_message(settings: Settings, err: Exception | str) -> str:
    """Why Flash can't be used, and the ways to fix it."""
    msg = f"Can't reach the ACE Music Flash service at {settings.flash_url} ({err})."
    if settings.flash_engine.strip().lower() == "auto":
        msg += (
            f" The built-in Flash engine isn't set up in {settings.flash_home} either, so there was nothing else to use."
            " To run Flash without the ACE Music app: `faw flash setup`, then `faw flash download --accept-licence`,"
            " then `faw flash check`. If you already set it up from another folder, set FAW_FLASH_HOME to that flash folder."
            " Or start the ACE Music app or service."
        )
    else:
        msg += " Start the ACE Music app or service, or set FAW_FLASH_ENGINE=auto to use the built-in engine (see docs/flash-engine.md)."
    return msg


class FlashModel:
    MODEL_ID = MODEL_ID
    ENGINE = "service"

    def __init__(self, settings: Settings, client: httpx.Client | None = None, poll_s: float = 2.0):
        self.s = settings
        self.client = client or httpx.Client(base_url=settings.flash_url, timeout=60.0)
        self.poll_s = poll_s

    def check(self) -> dict[str, Any]:
        try:
            info = self.client.get("/api/info").json()
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "engine": self.ENGINE, "detail": unreachable_message(self.s, e)}
        # readiness is warming, ready, failed or cold; warming finishes on its own.
        return {"ok": info.get("readiness") != "failed", "engine": self.ENGINE, "readiness": info.get("readiness"), "info": info}

    def render(
        self,
        *,
        abc: str,
        caption: str,
        lyrics: str,
        grid: Grid,
        seed: int | None = None,
        parts: Any = None,  # used only by the mock
        progress: Progress | None = None,
    ) -> GenResult:
        body: dict[str, Any] = {
            "caption": caption[:1000],
            "lyrics": lyrics,
            "score": abc,
            "bpm": round(grid.bpm, 2),
            "keyscale": grid.key,
            "timesignature": grid.beats_per_bar,
            "duration": round(grid.duration_s, 3),
            "streaming": False,
        }
        if seed is not None and seed >= 0:
            body["seed"] = int(seed)
        if progress:
            progress(0.02, "Flash: submitting")
        try:
            r = self.client.post("/api/sessions", json=body)
        except httpx.ConnectError as e:
            raise FlashError(unreachable_message(self.s, e)) from e
        r.raise_for_status()
        sid = r.json().get("id")
        if not sid:
            raise FlashError(f"Flash did not return a session id: {r.text[:300]}")
        started = time.monotonic()
        state: dict[str, Any] = {}
        while time.monotonic() - started < self.s.flash_timeout_s:
            q = self.client.get(f"/api/sessions/{sid}")
            q.raise_for_status()
            state = q.json()
            status = state.get("status")
            if status == DONE:
                break
            if status in FAILED:
                raise FlashError(f"Flash session {sid} ended with status {status!r}")
            if progress:
                el = time.monotonic() - started
                progress(min(0.9, 0.05 + el / 120), f"Flash: generating ({el:.0f}s)")
            time.sleep(self.poll_s)
        else:
            raise FlashError(f"Flash session {sid} timed out after {self.s.flash_timeout_s:.0f}s")
        a = self.client.get(f"/api/sessions/{sid}/wav")
        a.raise_for_status()
        audio = au.fit_length(au.read_audio(a.content, grid.sample_rate), grid.length)
        # The score Flash actually followed, for comparison with ours (best effort).
        followed = None
        try:
            sc = self.client.post(f"/api/sessions/{sid}/score")
            if sc.status_code == 200:
                followed = sc.json().get("abc")
        except Exception:  # noqa: BLE001
            pass
        opts = state.get("options") or {}
        if progress:
            progress(1.0, "Flash: done")
        return GenResult(
            audio=audio,
            seed=int(opts.get("seed", body.get("seed", -1)) or -1),
            model_id=MODEL_ID,
            settings={k: v for k, v in body.items() if k not in ("lyrics", "score")},
            info={"session_id": sid, "followed_score": followed},
        )

    def release(self) -> None:
        """Stop the Flash service so its GPU memory is free for ACE-Step."""
        try:
            self.client.post("/api/shutdown")
        except Exception:  # noqa: BLE001
            pass


class MockFlash:
    """Stands in for Flash without a GPU: renders the given parts with the guide synth.
    It is not a music model; nothing it makes should be judged for quality."""

    MODEL_ID = MODEL_ID
    ENGINE = "mock"

    def check(self) -> dict[str, Any]:
        return {"ok": True, "engine": self.ENGINE, "detail": "Mock Flash (built-in synth)"}

    def render(
        self,
        *,
        abc: str,
        caption: str,
        lyrics: str,
        grid: Grid,
        seed: int | None = None,
        parts: Any = None,
        progress: Progress | None = None,
    ) -> GenResult:
        from ..render import render_parts

        if not parts:
            raise FlashError("The mock needs the parts to render")
        audio, _ = render_parts(parts, grid, seed=seed or 0)
        mix = au.mix(list(audio.values()), grid.length)
        return GenResult(audio=mix, seed=int(seed or 0), model_id=MODEL_ID, settings={"caption": caption}, info={"mock": True})

    def release(self) -> None:
        pass


def get_flash_model(settings: Settings) -> Any:
    """The Flash engine to use: the mock, acemusic.cpp, the built-in engine or the service.

    FAW_FLASH_ENGINE picks "cpp", "builtin" or "service". "auto" (the default) uses
    acemusic.cpp once FAW_ACEMUSIC_DIR holds it and its models, with the built-in engine
    as its fallback; else the built-in engine once `faw flash setup` and `faw flash
    download` have run; else the service.
    """
    if settings.backend != "real":
        return MockFlash()
    from .flash_cpp import AceMusicCppFlash, FallbackFlash, cpp_ready
    from .flash_local import LocalFlash, find_builtin

    engine = settings.flash_engine.strip().lower()
    if engine not in ("auto", "cpp", "builtin", "service"):
        raise ValueError(f"FAW_FLASH_ENGINE must be auto, cpp, builtin or service, not {settings.flash_engine!r}")
    if engine == "cpp":
        return AceMusicCppFlash(settings)
    if engine == "builtin":
        return LocalFlash(find_builtin(settings) or settings)
    if engine == "auto":
        found = find_builtin(settings)
        builtin = LocalFlash(found) if found is not None else None
        if cpp_ready(settings):
            return FallbackFlash(AceMusicCppFlash(settings), builtin)
        if builtin is not None:
            return builtin
    return FlashModel(settings)


