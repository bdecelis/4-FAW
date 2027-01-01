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

import hashlib
import json
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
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


STYLE_PLACEMENTS = ("slot", "turn", "both")


@dataclass(frozen=True)
class StyleRef:
    """Follow the sound of another song (ACE Music 0.4.3+, the passage choice from 0.4.4).

    Flash takes about 20 seconds of the song's mix as audio tokens. start is where that
    passage begins, in seconds; None lets ACE Music take the loudest 20 seconds.
    placement is how the language model gets it: "slot" (the prompt's reference slot,
    ACE Music's default), "turn" (an earlier chat turn) or "both"."""

    path: str
    start: float | None = None
    placement: str = "slot"

    def __post_init__(self) -> None:
        if self.placement not in STYLE_PLACEMENTS:
            raise ValueError(f"The style placement must be one of {', '.join(STYLE_PLACEMENTS)}, not {self.placement!r}")
        if self.start is not None and self.start < 0:
            raise ValueError("The style passage can't start before the song does")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _song_id(reply: Any) -> str | None:
    """A library song's id from an upload's reply (the song object, or one wrapped in "song")."""
    if not isinstance(reply, dict):
        return None
    for obj in (reply, reply.get("song") or {}, reply.get("session") or {}):
        sid = obj.get("id") if isinstance(obj, dict) else None
        if isinstance(sid, str) and sid:
            return sid
    return None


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
        style: StyleRef | None = None,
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
        style_info: dict[str, Any] = {}
        if style is not None:
            style_info = self.style_reference(style, progress)
            body["style"] = style_info["song_id"]
            body["style_slot"] = style.placement in ("slot", "both")
            body["style_turn"] = style.placement in ("turn", "both")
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
            info={"session_id": sid, "followed_score": followed, **{f"style_{k}": v for k, v in style_info.items()}},
        )

    # -- a style taken from another song ------------------------------------------------------
    def _style_cache_path(self) -> Path:
        return self.s.data_dir / "flash-style-songs.json"

    def _cached_song(self, digest: str) -> str | None:
        try:
            sid = json.loads(self._style_cache_path().read_text(encoding="utf-8")).get(digest)
        except (OSError, ValueError):
            return None
        if not sid:
            return None
        try:
            ok = self.client.get(f"/api/sessions/{sid}").status_code == 200
        except httpx.HTTPError:
            ok = False
        return sid if ok else None

    def _remember_song(self, digest: str, sid: str) -> None:
        path = self._style_cache_path()
        try:
            known = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known = {}
        known[digest] = sid
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(known, indent=2), encoding="utf-8")

    def style_reference(self, style: StyleRef, progress: Progress | None = None) -> dict[str, Any]:
        """Put the song in ACE Music's library (once per file) and make its style clip.
        Returns {"song_id", "start", "end"}. Raises FlashError with what to do."""
        src = Path(style.path)
        if not src.is_file():
            raise FlashError(f"No song to take the style from at {src}")
        try:
            enc = self.client.get("/api/encoder")
        except httpx.ConnectError as e:
            raise FlashError(unreachable_message(self.s, e)) from e
        if enc.status_code == 404:
            raise FlashError("This ACE Music service can't take a style from a song. Update ACE Music to 0.4.4 or newer.")
        if enc.status_code == 200 and enc.json().get("installed") is False:
            raise FlashError(
                "Taking the style from a song needs ACE Music's audio encoder (4.4 GB). Install it in ACE Music's Setup"
                " (Audio encoder), or with `acemusic setup --audio-encoder`, then restart the service."
            )
        digest = _file_sha256(src)
        sid = self._cached_song(digest)
        if sid is None:
            if progress:
                progress(0.01, f"Flash: adding {src.name} to ACE Music's library")
            r = self.client.post(
                "/api/library/upload",
                content=src.read_bytes(),
                headers={"X-Filename": urllib.parse.quote(src.name)},
                timeout=300.0,
            )
            if r.status_code >= 400:
                raise FlashError(f"ACE Music didn't take {src.name} ({r.status_code}): {r.text[:300]}")
            sid = _song_id(r.json())
            if not sid:
                raise FlashError(f"ACE Music didn't say which song {src.name} became: {r.text[:300]}")
            self._remember_song(digest, sid)
        if progress:
            progress(0.015, "Flash: preparing the style passage")
        req: dict[str, Any] = {"kind": "style"}
        if style.start is not None:
            req["start"] = round(float(style.start), 2)
        r = self.client.post(f"/api/sessions/{sid}/reference", json=req, timeout=600.0)
        if r.status_code == 404:
            raise FlashError("This ACE Music service can't take a style from a song. Update ACE Music to 0.4.4 or newer.")
        if r.status_code >= 400:
            raise FlashError(f"ACE Music couldn't make the style passage ({r.status_code}): {r.text[:300]}")
        clip = r.json() if r.content else {}
        return {"song_id": sid, "start": clip.get("start"), "end": clip.get("end")}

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
        style: StyleRef | None = None,
    ) -> GenResult:
        from ..render import render_parts

        if not parts:
            raise FlashError("The mock needs the parts to render")
        if style is not None and not Path(style.path).is_file():
            raise FlashError(f"No song to take the style from at {style.path}")
        audio, _ = render_parts(parts, grid, seed=seed or 0)
        mix = au.mix(list(audio.values()), grid.length)
        info: dict[str, Any] = {"mock": True}
        if style is not None:
            info["style_ignored"] = "the mock can't follow a style"
        return GenResult(audio=mix, seed=int(seed or 0), model_id=MODEL_ID, settings={"caption": caption}, info=info)

    def release(self) -> None:
        pass


def get_flash_model(settings: Settings) -> Any:
    """The Flash engine to use: the mock, the built-in engine or the Flash service.

    FAW_FLASH_ENGINE picks "builtin" or "service"; "auto" (the default) uses the built-in
    engine once `faw flash setup` and `faw flash download` have run, else the service.
    """
    if settings.backend != "real":
        return MockFlash()
    from .flash_local import LocalFlash, find_builtin

    engine = settings.flash_engine.strip().lower()
    if engine not in ("auto", "builtin", "service"):
        raise ValueError(f"FAW_FLASH_ENGINE must be auto, builtin or service, not {settings.flash_engine!r}")
    if engine == "builtin":
        return LocalFlash(find_builtin(settings) or settings)
    if engine == "auto":
        found = find_builtin(settings)
        if found is not None:
            return LocalFlash(found)
    return FlashModel(settings)


