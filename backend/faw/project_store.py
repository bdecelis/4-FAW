"""Project folders: one SQLite database plus audio files named by content hash.

    data/projects/<project_id>/
        project.sqlite
        audio/<sha256>.wav

Takes and recipes are never changed after they are written; a new version is a new row.
Because of that, the song's state at any moment is just the project row and the track rows
(which take each track plays, its gain and so on). The history table keeps that state from
before each request, so the song can go back to it.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from . import audio as au
from . import loudness as ld
from .registry import MODES

SCHEMA = """
CREATE TABLE IF NOT EXISTS project (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('commercial', 'experimental')),
    sample_rate INTEGER NOT NULL,
    bpm REAL NOT NULL,
    beats_per_bar INTEGER NOT NULL,
    key TEXT NOT NULL,
    bars INTEGER NOT NULL,
    sections TEXT NOT NULL,
    plan TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS audio_file (
    hash TEXT PRIMARY KEY,
    sample_rate INTEGER NOT NULL,
    channels INTEGER NOT NULL,
    length INTEGER NOT NULL,
    peaks TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS track (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    position INTEGER NOT NULL,
    gain REAL NOT NULL DEFAULT 1.0,
    pan REAL NOT NULL DEFAULT 0.0,
    mute INTEGER NOT NULL DEFAULT 0,
    solo INTEGER NOT NULL DEFAULT 0,
    active_take_id TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS recipe (
    id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    method TEXT NOT NULL,
    model_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    instruction TEXT NOT NULL DEFAULT '',
    lyrics TEXT NOT NULL DEFAULT '',
    seed INTEGER,
    settings TEXT NOT NULL,
    bar_start INTEGER,
    bar_end INTEGER,
    grid TEXT NOT NULL,
    context_take_ids TEXT NOT NULL,
    context_hashes TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS take (
    id TEXT PRIMARY KEY,
    track_id TEXT NOT NULL,
    audio_hash TEXT NOT NULL REFERENCES audio_file(hash),
    length INTEGER NOT NULL,
    recipe_id TEXT REFERENCES recipe(id),
    parent_take_id TEXT,
    label TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS clip (
    id TEXT PRIMARY KEY,
    take_id TEXT NOT NULL REFERENCES take(id),
    start_bar REAL NOT NULL DEFAULT 0,
    offset INTEGER NOT NULL DEFAULT 0,
    length INTEGER NOT NULL,
    fade_in INTEGER NOT NULL DEFAULT 0,
    fade_out INTEGER NOT NULL DEFAULT 0
);
"""


# Tables added after the first release. Created on first use, so older projects gain them.
EXTRA_SCHEMA = """
CREATE TABLE IF NOT EXISTS audio_loudness (
    hash TEXT PRIMARY KEY,
    lufs REAL
);
CREATE TABLE IF NOT EXISTS history (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""

HISTORY_KEEP = 50
# Project fields that going back restores. The licence mode is left alone on purpose: going
# back must never switch a commercial project to experimental.
HISTORY_PROJECT_FIELDS = ("bpm", "beats_per_bar", "key", "bars", "sections", "plan")
TRACK_FIELDS = ("id", "name", "role", "position", "gain", "pan", "mute", "solo", "active_take_id", "created_at")


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:40] or "project"


@dataclass(frozen=True)
class Grid:
    bpm: float
    beats_per_bar: int
    bars: int
    sample_rate: int
    key: str

    @property
    def seconds_per_bar(self) -> float:
        return self.beats_per_bar * 60.0 / self.bpm

    @property
    def duration_s(self) -> float:
        return self.bars * self.seconds_per_bar

    @property
    def length(self) -> int:
        return int(round(self.duration_s * self.sample_rate))

    def bar_to_sample(self, bar: float) -> int:
        return int(round(bar * self.seconds_per_bar * self.sample_rate))

    def to_dict(self) -> dict[str, Any]:
        return {
            "bpm": self.bpm,
            "beats_per_bar": self.beats_per_bar,
            "bars": self.bars,
            "sample_rate": self.sample_rate,
            "key": self.key,
        }


class Project:
    """Access to one project folder. Safe to share between the API and the job worker."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.audio_dir = folder / "audio"
        self.db_path = folder / "project.sqlite"
        self._lock = threading.RLock()
        self._extra_ready = False

    # -- low level -----------------------------------------------------------------
    @contextmanager
    def db(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                if not self._extra_ready:
                    conn.executescript(EXTRA_SCHEMA)
                    self._extra_ready = True
                yield conn
                conn.commit()
            finally:
                conn.close()

    # -- project -------------------------------------------------------------------
    @property
    def id(self) -> str:
        return self.folder.name

    def info(self) -> dict[str, Any]:
        with self.db() as c:
            row = dict(c.execute("SELECT * FROM project").fetchone())
        row["sections"] = json.loads(row["sections"])
        row["plan"] = json.loads(row["plan"]) if row["plan"] else None
        return row

    def grid(self) -> Grid:
        p = self.info()
        return Grid(p["bpm"], p["beats_per_bar"], p["bars"], p["sample_rate"], p["key"])

    def update(self, **fields: Any) -> None:
        allowed = {"name", "mode", "bpm", "beats_per_bar", "key", "bars", "sections", "plan"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"Cannot update {sorted(bad)}")
        if "mode" in fields and fields["mode"] not in MODES:
            raise ValueError(f"Unknown mode {fields['mode']!r}")
        for k in ("sections", "plan"):
            if k in fields:
                fields[k] = json.dumps(fields[k]) if fields[k] is not None else None
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.db() as c:
            c.execute(f"UPDATE project SET {sets}", list(fields.values()))

    # -- audio ---------------------------------------------------------------------
    def put_audio(self, x: np.ndarray, sr: int | None = None) -> str:
        """Store audio by content hash and return the hash. Identical audio is stored once."""
        sr = sr or self.grid().sample_rate
        data = au.encode_wav(x, sr)
        h = au.content_hash(data)
        path = self.audio_dir / f"{h}.wav"
        with self.db() as c:
            if c.execute("SELECT 1 FROM audio_file WHERE hash = ?", (h,)).fetchone() is None:
                self.audio_dir.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                c.execute(
                    "INSERT INTO audio_file VALUES (?, ?, ?, ?, ?, ?)",
                    (h, sr, 2, len(x), json.dumps(au.peaks(x)), time.time()),
                )
            if c.execute("SELECT 1 FROM audio_loudness WHERE hash = ?", (h,)).fetchone() is None:
                c.execute("INSERT INTO audio_loudness VALUES (?, ?)", (h, ld.integrated_lufs(x, sr)))
        return h

    def loudness(self, h: str) -> float | None:
        """Integrated loudness (LUFS) of stored audio, measured once and cached. None = silent."""
        with self.db() as c:
            row = c.execute("SELECT lufs FROM audio_loudness WHERE hash = ?", (h,)).fetchone()
        if row is not None:
            return row["lufs"]
        path = self.audio_path(h)
        value = ld.integrated_lufs(au.read_audio(path, self.grid().sample_rate), self.grid().sample_rate) if path.exists() else None
        with self.db() as c:
            c.execute("INSERT OR REPLACE INTO audio_loudness VALUES (?, ?)", (h, value))
        return value

    def audio_path(self, h: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", h):
            raise ValueError("Bad audio hash")
        return self.audio_dir / f"{h}.wav"

    def load_audio(self, h: str) -> np.ndarray:
        return au.read_audio(self.audio_path(h), self.grid().sample_rate)

    def peaks(self, h: str) -> list[float]:
        with self.db() as c:
            row = c.execute("SELECT peaks FROM audio_file WHERE hash = ?", (h,)).fetchone()
        return json.loads(row["peaks"]) if row else []

    # -- tracks --------------------------------------------------------------------
    def add_track(self, name: str, role: str) -> str:
        tid = _id("trk")
        with self.db() as c:
            pos = c.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM track").fetchone()[0]
            c.execute(
                "INSERT INTO track (id, name, role, position, created_at) VALUES (?, ?, ?, ?, ?)",
                (tid, name, role, pos, time.time()),
            )
        return tid

    def tracks(self) -> list[dict[str, Any]]:
        with self.db() as c:
            return [dict(r) for r in c.execute("SELECT * FROM track ORDER BY position")]

    def track(self, track_id: str) -> dict[str, Any]:
        with self.db() as c:
            row = c.execute("SELECT * FROM track WHERE id = ?", (track_id,)).fetchone()
        if row is None:
            raise KeyError(f"No track {track_id}")
        return dict(row)

    def update_track(self, track_id: str, **fields: Any) -> None:
        allowed = {"name", "gain", "pan", "mute", "solo", "active_take_id", "position"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"Cannot update {sorted(bad)}")
        if not fields:
            return
        self.track(track_id)
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.db() as c:
            c.execute(f"UPDATE track SET {sets} WHERE id = ?", [*fields.values(), track_id])

    def delete_track(self, track_id: str) -> None:
        """Removes the track from the song. Its takes and recipes stay on disk for history."""
        with self.db() as c:
            c.execute("DELETE FROM track WHERE id = ?", (track_id,))

    # -- recipes and takes ---------------------------------------------------------
    def add_recipe(
        self,
        *,
        task: str,
        method: str,
        model_id: str,
        prompt: str,
        instruction: str = "",
        lyrics: str = "",
        seed: int | None = None,
        settings: dict[str, Any] | None = None,
        bar_range: tuple[int, int] | None = None,
        context_take_ids: list[str] | None = None,
    ) -> str:
        rid = _id("rcp")
        ctx = context_take_ids or []
        hashes = [self.take(t)["audio_hash"] for t in ctx]
        with self.db() as c:
            c.execute(
                "INSERT INTO recipe VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rid,
                    task,
                    method,
                    model_id,
                    prompt,
                    instruction,
                    lyrics,
                    seed,
                    json.dumps(settings or {}),
                    bar_range[0] if bar_range else None,
                    bar_range[1] if bar_range else None,
                    json.dumps(self.grid().to_dict()),
                    json.dumps(ctx),
                    json.dumps(hashes),
                    time.time(),
                ),
            )
        return rid

    def recipe(self, recipe_id: str) -> dict[str, Any]:
        with self.db() as c:
            row = c.execute("SELECT * FROM recipe WHERE id = ?", (recipe_id,)).fetchone()
        if row is None:
            raise KeyError(f"No recipe {recipe_id}")
        r = dict(row)
        for k in ("settings", "grid", "context_take_ids", "context_hashes"):
            r[k] = json.loads(r[k])
        return r

    def add_take(
        self,
        track_id: str,
        x: np.ndarray,
        *,
        recipe_id: str | None = None,
        parent_take_id: str | None = None,
        label: str = "",
        make_active: bool = True,
    ) -> str:
        self.track(track_id)
        grid = self.grid()
        x = au.fit_length(x, grid.length)
        h = self.put_audio(x, grid.sample_rate)
        take_id = _id("take")
        with self.db() as c:
            c.execute(
                "INSERT INTO take VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (take_id, track_id, h, len(x), recipe_id, parent_take_id, label, time.time()),
            )
            c.execute(
                "INSERT INTO clip (id, take_id, start_bar, offset, length) VALUES (?, ?, 0, 0, ?)",
                (_id("clip"), take_id, len(x)),
            )
        if make_active:
            self.update_track(track_id, active_take_id=take_id)
        return take_id

    def take(self, take_id: str) -> dict[str, Any]:
        with self.db() as c:
            row = c.execute("SELECT * FROM take WHERE id = ?", (take_id,)).fetchone()
        if row is None:
            raise KeyError(f"No take {take_id}")
        return dict(row)

    def takes(self, track_id: str) -> list[dict[str, Any]]:
        with self.db() as c:
            return [dict(r) for r in c.execute("SELECT * FROM take WHERE track_id = ? ORDER BY created_at", (track_id,))]

    def active_audio(self, track_id: str) -> np.ndarray | None:
        t = self.track(track_id)
        if not t["active_take_id"]:
            return None
        return self.load_audio(self.take(t["active_take_id"])["audio_hash"])

    def stale_takes(self) -> dict[str, list[str]]:
        """Active takes whose recipe listened to a take that is no longer the active one on
        its track. Returns {take_id: [outdated context take ids]}."""
        active = {t["active_take_id"] for t in self.tracks() if t["active_take_id"]}
        out: dict[str, list[str]] = {}
        for tid in active:
            tk = self.take(tid)
            if not tk["recipe_id"]:
                continue
            ctx = self.recipe(tk["recipe_id"])["context_take_ids"]
            old = [c for c in ctx if c not in active]
            if old:
                out[tid] = old
        return out

    def take_model_ids(self, take_id: str) -> list[str]:
        """Models that made the sound of a take. A comp or a bar retake also carries the models
        of the takes it was cut from, so the licence audit sees them."""
        tk = self.take(take_id)
        if not tk["recipe_id"]:
            return []
        rec = self.recipe(tk["recipe_id"])
        ids = [rec["model_id"], *rec["settings"].get("source_model_ids", [])]
        return list(dict.fromkeys(ids))

    def model_ids_in_use(self) -> list[str]:
        ids: list[str] = []
        for t in self.tracks():
            if t["active_take_id"]:
                ids.extend(self.take_model_ids(t["active_take_id"]))
        return list(dict.fromkeys(ids))

    # -- history ("go back") ------------------------------------------------------
    def state(self) -> dict[str, Any]:
        """The song as it is now: grid, plan and the track rows. Takes never change, so this
        is all that going back needs."""
        info = self.info()
        return {"project": {k: info[k] for k in HISTORY_PROJECT_FIELDS}, "tracks": [{k: t[k] for k in TRACK_FIELDS} for t in self.tracks()]}

    def save_state(self, label: str) -> str:
        """Keep the song's state from before a request. Only the newest HISTORY_KEEP stay."""
        hid = _id("hist")
        with self.db() as c:
            c.execute("INSERT INTO history VALUES (?, ?, ?, ?)", (hid, label[:120], json.dumps(self.state()), time.time()))
            old = c.execute(
                "SELECT id FROM history ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?", (HISTORY_KEEP,)
            ).fetchall()
            c.executemany("DELETE FROM history WHERE id = ?", [(r["id"],) for r in old])
        return hid

    def drop_state_if_unchanged(self, history_id: str) -> bool:
        """Remove a saved state when the request changed nothing (it failed, say)."""
        with self.db() as c:
            row = c.execute("SELECT state FROM history WHERE id = ?", (history_id,)).fetchone()
        if row is None or json.loads(row["state"]) != json.loads(json.dumps(self.state())):
            return False
        with self.db() as c:
            c.execute("DELETE FROM history WHERE id = ?", (history_id,))
        return True

    def history(self) -> list[dict[str, Any]]:
        """Saved states, newest first, without their contents."""
        with self.db() as c:
            rows = c.execute("SELECT id, label, created_at FROM history ORDER BY created_at DESC, rowid DESC").fetchall()
        return [dict(r) for r in rows]

    def restore(self, history_id: str) -> str:
        """Put the song back as it was in a saved state. The state just before going back is
        saved first, so going back can itself be undone. Returns that new state's id."""
        with self.db() as c:
            row = c.execute("SELECT label, state FROM history WHERE id = ?", (history_id,)).fetchone()
        if row is None:
            raise KeyError(f"No saved state {history_id}")
        state = json.loads(row["state"])
        undo_id = self.save_state(f"Before going back ({row['label']})")
        project = state["project"]
        self.update(**{k: project[k] for k in HISTORY_PROJECT_FIELDS if k in project})
        with self.db() as c:
            c.execute("DELETE FROM track")
            for t in state["tracks"]:
                cols = [k for k in TRACK_FIELDS if k in t]
                c.execute(
                    f"INSERT INTO track ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                    [t[k] for k in cols],
                )
        return undo_id

    def snapshot(self) -> dict[str, Any]:
        """Everything the UI needs to draw the project."""
        info = self.info()
        stale = self.stale_takes()
        tracks = []
        for t in self.tracks():
            takes = []
            reference: float | None = None
            for tk in self.takes(t["id"]):
                rec = self.recipe(tk["recipe_id"]) if tk["recipe_id"] else None
                lufs = self.loudness(tk["audio_hash"])
                if reference is None:
                    reference = lufs
                takes.append({**tk, "recipe": rec, "stale": tk["id"] in stale, "loudness_lufs": lufs})
            # Matched loudness: the gain that brings each take to the track's first audible
            # take, so switching takes while listening compares sound rather than level.
            for tk in takes:
                tk["match_db"] = ld.match_db(tk["loudness_lufs"], reference)
            tracks.append({**t, "takes": takes, "reference_lufs": reference})
        return {"project": info, "tracks": tracks}


class ProjectStore:
    def __init__(self, data_dir: Path):
        self.root = Path(data_dir) / "projects"
        self.root.mkdir(parents=True, exist_ok=True)

    def create(
        self,
        name: str,
        mode: str = "experimental",
        *,
        bpm: float = 90.0,
        beats_per_bar: int = 4,
        key: str = "C minor",
        bars: int = 16,
        sections: list[dict[str, Any]] | None = None,
        sample_rate: int = 48000,
    ) -> Project:
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}")
        if not (30 <= bpm <= 300):
            raise ValueError("Tempo must be between 30 and 300 BPM")
        if not (1 <= bars <= 512):
            raise ValueError("Length must be between 1 and 512 bars")
        pid = f"{_slug(name)}-{uuid.uuid4().hex[:6]}"
        folder = self.root / pid
        folder.mkdir(parents=True)
        project = Project(folder)
        with project.db() as c:
            c.executescript(SCHEMA)
            c.execute(
                "INSERT INTO project VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    pid,
                    name,
                    mode,
                    sample_rate,
                    float(bpm),
                    beats_per_bar,
                    key,
                    bars,
                    json.dumps(sections or [{"name": "main", "start_bar": 0, "bars": bars}]),
                    None,
                    time.time(),
                ),
            )
        return project

    def open(self, project_id: str) -> Project:
        if not re.fullmatch(r"[a-z0-9-]+", project_id):
            raise KeyError("Bad project id")
        folder = self.root / project_id
        if not (folder / "project.sqlite").exists():
            raise KeyError(f"No project {project_id}")
        return Project(folder)

    def list(self) -> list[dict[str, Any]]:
        out = []
        for folder in sorted(self.root.iterdir()):
            if (folder / "project.sqlite").exists():
                info = Project(folder).info()
                out.append({k: info[k] for k in ("id", "name", "mode", "bpm", "key", "bars", "created_at")})
        return sorted(out, key=lambda p: p["created_at"], reverse=True)
