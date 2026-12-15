"""One GPU job queue.

A consumer machine cannot hold every model in memory at once, so all model work
goes through a single worker thread and runs one job at a time, in order.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

Listener = Callable[[dict[str, Any]], None]


@dataclass
class Job:
    id: str
    kind: str
    project_id: str | None
    title: str
    status: str = "queued"  # queued, running, done, failed
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


JobFn = Callable[[Callable[[float, str], None]], Any]


class JobQueue:
    def __init__(self, keep: int = 200):
        self._q: "queue.Queue[tuple[Job, JobFn] | None]" = queue.Queue()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._listeners: list[Listener] = []
        self._lock = threading.Lock()
        self._keep = keep
        self._thread = threading.Thread(target=self._run, name="faw-gpu-worker", daemon=True)
        self._thread.start()

    def subscribe(self, fn: Listener) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(fn)

        def unsubscribe() -> None:
            with self._lock:
                if fn in self._listeners:
                    self._listeners.remove(fn)

        return unsubscribe

    def _emit(self, job: Job) -> None:
        with self._lock:
            listeners = list(self._listeners)
        event = {"type": "job", "job": job.to_dict()}
        for fn in listeners:
            try:
                fn(event)
            except Exception:  # noqa: BLE001  (a broken listener must not stop the queue)
                pass

    def submit(self, kind: str, fn: JobFn, *, project_id: str | None = None, title: str = "") -> Job:
        job = Job(id=f"job_{uuid.uuid4().hex[:10]}", kind=kind, project_id=project_id, title=title or kind)
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > self._keep:
                old = self._order.pop(0)
                if self._jobs[old].status in ("done", "failed"):
                    del self._jobs[old]
                else:
                    self._order.insert(0, old)
                    break
        self._emit(job)
        self._q.put((job, fn))
        return job

    def get(self, job_id: str) -> Job:
        return self._jobs[job_id]

    def list(self) -> list[Job]:
        with self._lock:
            return [self._jobs[i] for i in self._order if i in self._jobs]

    def wait(self, job_id: str, timeout: float = 60.0) -> Job:
        """Block until a job finishes (used by tests and the CLI)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            job = self._jobs[job_id]
            if job.status in ("done", "failed"):
                return job
            time.sleep(0.02)
        raise TimeoutError(job_id)

    def stop(self) -> None:
        self._q.put(None)

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            job, fn = item
            job.status, job.started_at = "running", time.time()
            self._emit(job)
            last = [0.0]

            def progress(frac: float, message: str = "") -> None:
                job.progress = max(0.0, min(1.0, float(frac)))
                job.message = message
                now = time.monotonic()
                if now - last[0] > 0.2 or frac >= 1.0:
                    last[0] = now
                    self._emit(job)

            try:
                job.result = fn(progress)
                job.status, job.progress = "done", 1.0
            except Exception as e:  # noqa: BLE001
                job.status = "failed"
                job.error = f"{type(e).__name__}: {e}"
                job.message = job.error
                traceback.print_exc()
            job.finished_at = time.time()
            self._emit(job)
