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
from .flow import Flow, FlowError, FlowFiles, catalog_json, presets
from .flow_runner import FlowRunner
from .jobs import JobQueue
from .models import get_music_model
from .models.base import MusicModel
from .pipeline import SEED_OPTIONS, StemBuilder
from .planner import ArrangementPlan, Planner
from .project_store import Project, ProjectStore
from .registry import MODES, LicenceError, Registry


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


class FlowCheckRequest(BaseModel):
    flow: Flow
    mode: Literal["commercial", "experimental"] = "commercial"


class FlowRunRequest(BaseModel):
    flow: Flow
    force: list[str] = []  # steps to run again even if their results are kept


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
    flow_runner: FlowRunner | None = None,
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
    flows = flow_runner or FlowRunner(settings, registry, model=model, planner=planner)
    flow_runs: dict[str, dict[str, Any]] = {}  # job id -> live status of each step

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
        p.update(plan=plan.model_dump(), sections=[s.model_dump() for s in plan.sections], **grid_changes)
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

        def run(progress: Any) -> list[dict[str, Any]]:
            if body.method == "fallback":
                built = builder.build_fallback(plan, cover_strength=body.cover_strength, base_seed=body.seed, progress=progress)
            else:
                built = builder.build_layered(plan, seed_option=body.seed_option, base_seed=body.seed, progress=progress)
            return [b.__dict__ for b in built]

        title = "Build stems (fallback)" if body.method == "fallback" else "Build stems"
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
        p.delete_track(tid)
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
            p.add_take(tid, x, label=f"imported: {file.filename}")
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

        def run(progress: Any) -> str:
            return builder.regenerate(tid, prompt=body.prompt, seed=body.seed, progress=progress)

        return queue.submit("regenerate", run, project_id=pid, title="Make a new take").to_dict()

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

    # -- flows (the node editor) -----------------------------------------------------
    @app.get("/api/flows/catalog")
    def flow_catalog() -> dict[str, Any]:
        return catalog_json(registry) | {"backend": settings.backend}

    @app.get("/api/flows/presets")
    def flow_presets() -> list[dict[str, Any]]:
        return presets()

    @app.post("/api/flows/check")
    def flow_check(body: FlowCheckRequest) -> dict[str, Any]:
        return flows.preview(body.flow, body.mode)

    @app.get("/api/flows/results/{key}/{rel:path}")
    def flow_result_file(key: str, rel: str) -> FileResponse:
        try:
            path = flows.cache.file(key, rel)
        except (ValueError, FileNotFoundError):
            raise HTTPException(404, "No such result") from None
        media = "audio/wav" if path.suffix == ".wav" else "audio/midi" if path.suffix == ".mid" else "application/octet-stream"
        return FileResponse(path, media_type=media, filename=path.name)

    @app.get("/api/projects/{pid}/flows")
    def list_flows(pid: str) -> list[dict[str, Any]]:
        return FlowFiles(open_project(pid).folder).list()

    @app.get("/api/projects/{pid}/flows/{slug}")
    def get_flow(pid: str, slug: str) -> dict[str, Any]:
        try:
            return FlowFiles(open_project(pid).folder).load(slug).model_dump()
        except KeyError:
            raise HTTPException(404, "No such flow") from None

    @app.put("/api/projects/{pid}/flows")
    def save_flow(pid: str, flow: Flow) -> dict[str, Any]:
        files = FlowFiles(open_project(pid).folder)
        return {"slug": files.save(flow), "flows": files.list()}

    @app.delete("/api/projects/{pid}/flows/{slug}")
    def delete_flow(pid: str, slug: str) -> list[dict[str, Any]]:
        files = FlowFiles(open_project(pid).folder)
        if not files.delete(slug):
            raise HTTPException(404, "No such flow")
        return files.list()

    @app.post("/api/projects/{pid}/flows/run")
    def run_flow(pid: str, body: FlowRunRequest) -> dict[str, Any]:
        p = open_project(pid)
        mode = p.info()["mode"]
        check = flows.preview(body.flow, mode)
        if check["problems"]:
            raise HTTPException(400, {"message": "The flow can't run yet", "problems": check["problems"]})
        state: dict[str, Any] = {"nodes": {}, "result": None}

        def on_status(nid: str, rec: dict[str, Any]) -> None:
            state["nodes"][nid] = dict(rec)

        def run(progress: Any) -> dict[str, Any]:
            try:
                res = flows.run(body.flow, mode, progress, status=on_status, force=set(body.force))
            except FlowError as e:
                raise RuntimeError(str(e)) from None
            state["result"] = res
            return {k: res[k] for k in ("ran", "reused", "failed", "seconds")}

        job = queue.submit("flow", run, project_id=pid, title=f"Run flow: {body.flow.name}")
        flow_runs[job.id] = state
        while len(flow_runs) > 50:
            flow_runs.pop(next(iter(flow_runs)))
        return job.to_dict()

    @app.get("/api/flows/runs/{job_id}")
    def flow_run_status(job_id: str) -> dict[str, Any]:
        if job_id not in flow_runs:
            raise HTTPException(404, "No such flow run")
        try:
            job = queue.get(job_id).to_dict()
        except KeyError:
            job = None
        return {"job": job, **flow_runs[job_id]}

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
