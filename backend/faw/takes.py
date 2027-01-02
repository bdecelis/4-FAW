"""Comping: build one take of a stem from the best bars of several takes.

Every request for a new version of a stem keeps a take (nothing is thrown away), and the
takes of a track sit on the same grid. A comp picks, bar by bar, which take to hear. The
pieces are levelled to the track's first take (matched loudness) and joined with short
equal-power crossfades, then saved as a new take with a recipe that lists where each bar
came from. The idea comes from Composer's "combine the best parts" (MIT, newyorkcompute);
the code here is our own.

This is FAW's own editing, not a model: the recipe's model is "faw-edit", and the models
that made the source takes are kept in settings["source_model_ids"] for the licence audit.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import audio as au
from . import loudness as ld
from .project_store import Project

EDIT_MODEL_ID = "faw-edit"
DEFAULT_CROSSFADE_MS = 10.0


@dataclass(frozen=True)
class Run:
    take_id: str
    start_bar: int
    end_bar: int  # exclusive


def runs_from_bar_takes(bar_takes: list[str]) -> list[Run]:
    """[a, a, b, b, b, a] -> runs of the same take."""
    runs: list[Run] = []
    for i, tid in enumerate(bar_takes):
        if runs and runs[-1].take_id == tid:
            runs[-1] = Run(tid, runs[-1].start_bar, i + 1)
        else:
            runs.append(Run(tid, i, i + 1))
    return runs


def equal_power_weights(n: int, boundaries: list[int], fade: int) -> list[np.ndarray]:
    """Weights for len(boundaries)+1 consecutive pieces of an n-sample signal.

    Piece k covers [boundaries[k-1], boundaries[k]). Around each boundary the outgoing piece
    fades out with cos and the incoming one fades in with sin over `fade` samples centred on
    the boundary, so the summed power stays constant. Outside the fades a piece's weight is
    exactly 1 or 0, which keeps the untouched bars bit-exact."""
    edges = [0, *boundaries, n]
    out = []
    half = fade // 2
    for k in range(len(edges) - 1):
        w = np.zeros(n, dtype=np.float32)
        a, b = edges[k], edges[k + 1]
        w[a:b] = 1.0
        if k > 0 and fade > 0:
            lo, hi = max(0, a - half), min(n, a - half + fade)
            t = (np.arange(lo, hi) - (a - half) + 0.5) / fade
            w[lo:hi] = np.sin(t * np.pi / 2)
        if k < len(edges) - 2 and fade > 0:
            lo, hi = max(0, b - half), min(n, b - half + fade)
            t = (np.arange(lo, hi) - (b - half) + 0.5) / fade
            w[lo:hi] = np.cos(t * np.pi / 2)
        out.append(w)
    return out


def splice(pieces: list[np.ndarray], boundaries: list[int], fade: int) -> np.ndarray:
    """Join equal-length stereo pieces at the boundaries (sample positions)."""
    n = len(pieces[0])
    weights = equal_power_weights(n, boundaries, fade)
    out = np.zeros((n, 2), dtype=np.float32)
    for x, w in zip(pieces, weights):
        out += au.fit_length(x, n) * w[:, None]
    return out


def source_context(project: Project, take_ids: list[str], track_id: str) -> tuple[list[str], list[str]]:
    """What the sources listened to (takes on other tracks) and the models that made them."""
    ctx: list[str] = []
    models: list[str] = []
    for tid in take_ids:
        tk = project.take(tid)
        models.extend(project.take_model_ids(tid))
        if tk["recipe_id"]:
            for c in project.recipe(tk["recipe_id"])["context_take_ids"]:
                try:
                    if project.take(c)["track_id"] != track_id:
                        ctx.append(c)
                except KeyError:
                    continue
    return list(dict.fromkeys(ctx)), list(dict.fromkeys(models))


def comp_takes(
    project: Project,
    track_id: str,
    bar_takes: list[str],
    *,
    crossfade_ms: float = DEFAULT_CROSSFADE_MS,
    match_loudness: bool = True,
) -> str:
    """Make a new take from bar_takes (one take id per bar of the song). Returns its id.

    With match_loudness, each piece gets the gain that brings its take to the track's first
    audible take, the same gain the player uses when switching takes."""
    grid = project.grid()
    if len(bar_takes) != grid.bars:
        raise ValueError(f"Give one take per bar: the song has {grid.bars} bars, got {len(bar_takes)}")
    track_takes = {tk["id"]: tk for tk in project.takes(track_id)}
    if not track_takes:
        raise ValueError("This track has no takes to comp")
    unknown = sorted({t for t in bar_takes if t not in track_takes})
    if unknown:
        raise ValueError(f"These takes are not on this track: {', '.join(unknown)}")
    if not (0 <= crossfade_ms <= 200):
        raise ValueError("The crossfade must be between 0 and 200 ms")

    runs = runs_from_bar_takes(bar_takes)
    used = list(dict.fromkeys(r.take_id for r in runs))
    reference = None
    for tk in project.takes(track_id):
        reference = project.loudness(tk["audio_hash"])
        if reference is not None:
            break
    gains = {
        tid: ld.db_to_gain(ld.match_db(project.loudness(track_takes[tid]["audio_hash"]), reference)) if match_loudness else 1.0
        for tid in used
    }
    audio = {tid: project.load_audio(track_takes[tid]["audio_hash"]) for tid in used}
    pieces = [au.fit_length(audio[r.take_id], grid.length) * gains[r.take_id] for r in runs]
    boundaries = [grid.bar_to_sample(r.start_bar) for r in runs[1:]]
    fade = int(round(crossfade_ms / 1000 * grid.sample_rate))
    y = splice(pieces, boundaries, fade)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.999:
        y *= 0.999 / peak

    ctx, models = source_context(project, used, track_id)
    segments = [
        {"take_id": r.take_id, "start_bar": r.start_bar, "end_bar": r.end_bar, "gain_db": round(20 * np.log10(gains[r.take_id]), 2)}
        for r in runs
    ]
    rid = project.add_recipe(
        task="comp",
        method="comp",
        model_id=EDIT_MODEL_ID,
        prompt="Comp of " + ", ".join(_take_name(project, track_id, t) for t in used),
        settings={
            "bar_takes": bar_takes,
            "segments": segments,
            "crossfade_ms": crossfade_ms,
            "match_loudness": match_loudness,
            "source_take_ids": used,
            "source_model_ids": models,
        },
        context_take_ids=ctx,
    )
    parent = project.track(track_id)["active_take_id"]
    return project.add_take(track_id, y, recipe_id=rid, parent_take_id=parent, label="comp")


def _take_name(project: Project, track_id: str, take_id: str) -> str:
    ids = [tk["id"] for tk in project.takes(track_id)]
    return f"take {ids.index(take_id) + 1}" if take_id in ids else take_id
