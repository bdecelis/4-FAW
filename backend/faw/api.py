"""HTTP and WebSocket API for the browser UI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from . import audio as au
from .config import Settings, get_settings
from .experiments import DEFAULT_LYRICS_A, DEFAULT_LYRICS_B, M1Options, M1Runner
from .jobs import JobQueue
from .models import get_music_model
from .models.base import MusicModel
from .pipeline import SEED_OPTIONS, StemBuilder
from .planner import ArrangementPlan, Planner
from .project_store import Project, ProjectStore
from .registry import MODES, LicenceError, Registry
from .takes import comp_takes


class NewProject(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    mode: Literal["commercial", "experimental"] = "experimental"
    bpm: float = Field(default=90, ge=30, le=300)
    beats_per_bar: int = 4
    key: str = "C minor"
    bars: int = Field(default=16, ge=1, le=512)


class ProjectPatch(BaseModel):
    name: str | None = None
    mode: Literal["commercial", "experimental"] | None = None


class PlanRequest(BaseModel):
    description: str = Field(min_length=1, max_length=2000)
    lyrics: str = ""
    # Let the planner choose tempo and key (only used before any audio exists).
    let_planner_choose_grid: bool = False


class BuildRequest(BaseModel):
    method: Literal["layered", "fallback"] = "layered"
    seed_option: Literal["lego_silence", "text2music"] = "lego_silence"
    seed: int | None = None
    cover_strength: float = Field(default=0.8, ge=0, le=1)


class NewTrack(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    role: str = "other"


class TrackPatch(BaseModel):
    name: str | None = None
    gain: float | None = Field(default=None, ge=0, le=4)
    pan: float | None = Field(default=None, ge=-1, le=1)
    mute: bool | None = None
    solo: bool | None = None
    active_take_id: str | None = None


class RegenerateRequest(BaseModel):
    prompt: str | None = None
    seed: int | None = None


class RetakeRequest(BaseModel):
    # Bars counted from 0; end_bar is not included (bars 0-4 = the first four bars).
    start_bar: int = Field(ge=0)
    end_bar: int = Field(ge=1)
    prompt: str | None = None
    seed: int | None = None


class CompRequest(BaseModel):
    # One take id per bar of the song.
    bar_takes: list[str] = Field(min_length=1, max_length=512)
    crossfade_ms: float = Field(default=10.0, ge=0, le=200)
    match_loudness: bool = True


class M1Request(BaseModel):
    description: str = "dusty 90 bpm boom bap with Rhodes and upright bass"
    bars: int = Field(default=8, ge=4, le=64)
    bpm: float | None = None
    key: str | None = None
    seed: int = 1234
    methods: list[Literal["layered_lego", "layered_text", "fallback"]] = ["layered_lego", "layered_text", "fallback"]
    vocals: bool = True
    lyrics_a: str = DEFAULT_LYRICS_A
    lyrics_b: str = DEFAULT_LYRICS_B
    mode: Literal["commercial", "experimental"] = "commercial"


def create_app(
    settings: Settings | None = None,
    *,
    model: MusicModel | None = None,
    planner: Planner | None = None,
    queue: JobQueue | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Future Audio Workstation", version=__version__)
    store = ProjectStore(settings.data_dir)
    registry = Registry.load()
    model = model or get_music_model(settings)
    planner = planner or Planner(settings)
    queue = queue or JobQueue()
    app.state.settings, app.state.store, app.state.registry = settings, store, registry
    app.state.model, app.state.planner, app.state.queue = model, planner, queue
    projects: dict[str, Project] = {}

    def open_project(pid: str) -> Project:
        if pid not in projects:
            try:
                projects[pid] = store.open(pid)
            except KeyError:
                raise HTTPException(404, "No such project") from None
        return projects[pid]

    def snapshot(p: Project) -> dict[str, Any]:
        snap = p.snapshot()
        snap["licence_audit"] = registry.audit(p.model_ids_in_use(), snap["project"]["mode"])
        return snap

    def has_audio(p: Project) -> bool:
        return any(p.takes(t["id"]) for t in p.tracks())

    # -- history: the song is saved as it was before each request ---------------------
    def remembered(p: Project, label: str, fn: Any) -> Any:
        """Run fn() after saving the song's state under label, so the user can go back to
        before this request. A request that changed nothing leaves no entry."""
        hid = p.save_state(label)
        try:
            return fn()
        finally:
            p.drop_state_if_unchanged(hid)

    def busy(pid: str) -> bool:
        return any(j.project_id == pid and j.status in ("queued", "running") for j in queue.list())

    # -- status --------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "version": __version__,
            "backend": settings.backend,
            "music_model": model.check(),
            "planner": planner.check(),
            "data_dir": str(settings.data_dir),
        }

    @app.get("/api/registry")
    def get_registry() -> dict[str, Any]:
        return {
            "checked_on": registry.checked_on,
            "note": registry.note,
            "models": [
                {**e.to_dict(), "allowed": {m: registry.allowed(e, m) for m in MODES}} for e in registry.all()
            ],
        }

    # -- projects ------------------------------------------------------------------
    @app.get("/api/projects")
    def list_projects() -> list[dict[str, Any]]:
        return store.list()

    @app.post("/api/projects")
    def new_project(body: NewProject) -> dict[str, Any]:
        try:
            p = store.create(body.name, body.mode, bpm=body.bpm, beats_per_bar=body.beats_per_bar, key=body.key, bars=body.bars)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        projects[p.id] = p
        return snapshot(p)

    @app.get("/api/projects/{pid}")
    def get_project(pid: str) -> dict[str, Any]:
        return snapshot(open_project(pid))

    @app.patch("/api/projects/{pid}")
    def patch_project(pid: str, body: ProjectPatch) -> dict[str, Any]:
        p = open_project(pid)
        p.update(**body.model_dump(exclude_none=True))
        return snapshot(p)

    # -- plan ----------------------------------------------------------------------
    @app.post("/api/projects/{pid}/plan")
    def make_plan(pid: str, body: PlanRequest) -> dict[str, Any]:
        p = open_project(pid)

        def run(progress: Any) -> dict[str, Any]:
            return remembered(p, "Plan the arrangement", lambda: plan_now(progress))

        def plan_now(progress: Any) -> dict[str, Any]:
            info = p.info()
            free = body.let_planner_choose_grid and not has_audio(p)
            progress(0.1, "Planning the arrangement")
            plan = planner.plan(
                body.description,
                bpm=None if free else info["bpm"],
                key=None if free else info["key"],
                beats_per_bar=info["beats_per_bar"],
                bars=info["bars"],
                lyrics=body.lyrics,
            )
            if free:
                p.update(bpm=plan.bpm, key=plan.key)
            p.update(plan=plan.model_dump(), sections=[s.model_dump() for s in plan.sections])
            return plan.model_dump()

        return queue.submit("plan", run, project_id=pid, title="Plan the arrangement").to_dict()

    @app.put("/api/projects/{pid}/plan")
    def put_plan(pid: str, plan: ArrangementPlan) -> dict[str, Any]:
        p = open_project(pid)
        info = p.info()
        grid_changes = {
            k: getattr(plan, k)
            for k in ("bpm", "key", "beats_per_bar", "bars")
            if getattr(plan, k) != info[k]
        }
        if grid_changes and has_audio(p):
            raise HTTPException(409, f"The project already has audio, so tempo, key, metre and length are fixed: {grid_changes}")
        remembered(p, "Edit the plan", lambda: p.update(plan=plan.model_dump(), sections=[s.model_dump() for s in plan.sections], **grid_changes))
        return snapshot(p)

    @app.post("/api/projects/{pid}/build")
    def build(pid: str, body: BuildRequest) -> dict[str, Any]:
        p = open_project(pid)
        info = p.info()
        if not info["plan"]:
            raise HTTPException(400, "Make or save an arrangement plan first")
        plan = ArrangementPlan.model_validate(info["plan"])
        builder = StemBuilder(p, model, registry)
        # Check the licence before queueing, so the user hears about it at once.
        try:
            for task in ("lego", "text2music") if body.method == "layered" else ("text2music", "extract", "cover"):
                builder._check(task)
        except LicenceError as e:
            raise HTTPException(403, str(e)) from None

        title = "Build stems (fallback)" if body.method == "fallback" else "Build stems"

        def run(progress: Any) -> list[dict[str, Any]]:
            def go() -> list[Any]:
                if body.method == "fallback":
                    return builder.build_fallback(plan, cover_strength=body.cover_strength, base_seed=body.seed, progress=progress)
                return builder.build_layered(plan, seed_option=body.seed_option, base_seed=body.seed, progress=progress)

            return [b.__dict__ for b in remembered(p, title, go)]

        return queue.submit("build", run, project_id=pid, title=title).to_dict()

    # -- tracks --------------------------------------------------------------------
    @app.post("/api/projects/{pid}/tracks")
    def new_track(pid: str, body: NewTrack) -> dict[str, Any]:
        p = open_project(pid)
        p.add_track(body.name, body.role)
        return snapshot(p)

    @app.patch("/api/projects/{pid}/tracks/{tid}")
    def patch_track(pid: str, tid: str, body: TrackPatch) -> dict[str, Any]:
        p = open_project(pid)
        fields = body.model_dump(exclude_none=True)
        for k in ("mute", "solo"):
            if k in fields:
                fields[k] = int(fields[k])
        if "active_take_id" in fields:
            try:
                if p.take(fields["active_take_id"])["track_id"] != tid:
                    raise HTTPException(400, "That take belongs to another track")
            except KeyError:
                raise HTTPException(404, "No such take") from None
        try:
            p.update_track(tid, **fields)
        except KeyError:
            raise HTTPException(404, "No such track") from None
        return snapshot(p)

    @app.delete("/api/projects/{pid}/tracks/{tid}")
    def delete_track(pid: str, tid: str) -> dict[str, Any]:
        p = open_project(pid)
        try:
            name = p.track(tid)["name"]
        except KeyError:
            raise HTTPException(404, "No such track") from None
        remembered(p, f"Remove the track {name}", lambda: p.delete_track(tid))
        return snapshot(p)

    @app.post("/api/projects/{pid}/tracks/{tid}/upload")
    async def upload(pid: str, tid: str, file: UploadFile = File(...)) -> dict[str, Any]:
        p = open_project(pid)
        data = await file.read()
        try:
            x = au.read_audio(data, p.grid().sample_rate)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"Could not read that audio file: {e}") from None
        try:
            name = p.track(tid)["name"]
            remembered(p, f"Import audio to {name}", lambda: p.add_take(tid, x, label=f"imported: {file.filename}"))
        except KeyError:
            raise HTTPException(404, "No such track") from None
        return snapshot(p)

    @app.post("/api/projects/{pid}/tracks/{tid}/regenerate")
    def regenerate(pid: str, tid: str, body: RegenerateRequest) -> dict[str, Any]:
        p = open_project(pid)
        try:
            p.track(tid)
        except KeyError:
            raise HTTPException(404, "No such track") from None
        builder = StemBuilder(p, model, registry)
        try:
            builder._check("lego")
        except LicenceError as e:
            raise HTTPException(403, str(e)) from None

        name = p.track(tid)["name"]

        def run(progress: Any) -> str:
            return remembered(p, f"New take of {name}", lambda: builder.regenerate(tid, prompt=body.prompt, seed=body.seed, progress=progress))

        return queue.submit("regenerate", run, project_id=pid, title="Make a new take").to_dict()

    @app.post("/api/projects/{pid}/tracks/{tid}/retake")
    def retake(pid: str, tid: str, body: RetakeRequest) -> dict[str, Any]:
        """Change only some bars of a track's active take (ACE-Step repaint, spliced back)."""
        p = open_project(pid)
        try:
            track = p.track(tid)
        except KeyError:
            raise HTTPException(404, "No such track") from None
        bars = p.grid().bars
        if not (body.start_bar < body.end_bar <= bars):
            raise HTTPException(400, f"Choose bars inside the song: 1 to {bars}")
        if not track["active_take_id"]:
            raise HTTPException(400, "This track has no audio yet, so there are no bars to change")
        builder = StemBuilder(p, model, registry)
        try:
            builder._check("repaint")
        except LicenceError as e:
            raise HTTPException(403, str(e)) from None
        span = f"bars {body.start_bar + 1}-{body.end_bar}" if body.end_bar - body.start_bar > 1 else f"bar {body.start_bar + 1}"
        label = f"Retake {span} of {track['name']}"

        def run(progress: Any) -> str:
            return remembered(
                p,
                label,
                lambda: builder.retake_bars(tid, body.start_bar, body.end_bar, prompt=body.prompt, seed=body.seed, progress=progress),
            )

        return queue.submit("retake", run, project_id=pid, title=label).to_dict()

    @app.post("/api/projects/{pid}/tracks/{tid}/comp")
    def comp(pid: str, tid: str, body: CompRequest) -> dict[str, Any]:
        """Save a comp: one take made from the chosen take for each bar."""
        p = open_project(pid)
        try:
            name = p.track(tid)["name"]
        except KeyError:
            raise HTTPException(404, "No such track") from None
        try:
            remembered(
                p,
                f"Comp of {name}",
                lambda: comp_takes(p, tid, body.bar_takes, crossfade_ms=body.crossfade_ms, match_loudness=body.match_loudness),
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return snapshot(p)

    # -- going back ----------------------------------------------------------------
    @app.get("/api/projects/{pid}/history")
    def history(pid: str) -> list[dict[str, Any]]:
        return open_project(pid).history()

    @app.post("/api/projects/{pid}/history/{hid}/restore")
    def restore(pid: str, hid: str) -> dict[str, Any]:
        p = open_project(pid)
        if busy(pid):
            raise HTTPException(409, "Wait for this project's jobs to finish before going back")
        try:
            p.restore(hid)
        except KeyError:
            raise HTTPException(404, "No such saved state") from None
        return snapshot(p)

    # -- audio ---------------------------------------------------------------------
    @app.get("/api/projects/{pid}/audio/{h}")
    def get_audio(pid: str, h: str) -> FileResponse:
        p = open_project(pid)
        try:
            path = p.audio_path(h)
        except ValueError:
            raise HTTPException(400, "Bad audio id") from None
        if not path.exists():
            raise HTTPException(404, "No such audio")
        return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "public, max-age=31536000, immutable"})

    @app.get("/api/projects/{pid}/audio/{h}/peaks")
    def get_peaks(pid: str, h: str) -> list[float]:
        return open_project(pid).peaks(h)

    # -- jobs and experiments ------------------------------------------------------
    @app.get("/api/jobs")
    def jobs() -> list[dict[str, Any]]:
        return [j.to_dict() for j in queue.list()]

    @app.post("/api/experiments/m1")
    def m1(body: M1Request) -> dict[str, Any]:
        runner = M1Runner(store, model, planner, registry, settings.data_dir / "experiments")
        opts = M1Options(
            description=body.description,
            bars=body.bars,
            bpm=body.bpm,
            key=body.key,
            base_seed=body.seed,
            methods=tuple(body.methods),
            vocals=body.vocals,
            lyrics_a=body.lyrics_a,
            lyrics_b=body.lyrics_b,
            mode=body.mode,
        )

        def run(progress: Any) -> dict[str, Any]:
            report = runner.run(opts, progress)
            return {"summary": report["summary"], "output_folder": report["output_folder"], "vocals": report["vocals"]}

        return queue.submit("m1", run, title="Milestone 1 tests").to_dict()

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        unsubscribe = queue.subscribe(lambda e: loop.call_soon_threadsafe(events.put_nowait, e))
        try:
            await socket.send_json({"type": "hello", "jobs": [j.to_dict() for j in queue.list()]})
            while True:
                await socket.send_json(await events.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            unsubscribe()

    # Serve the built UI from the same port when it exists (npm run build).
    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")

    return app
