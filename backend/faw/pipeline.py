"""Stem generation.

Default path (layered): build the song one stem at a time. Each stem after the first
is made with ACE-Step's lego task, listening to a mix of the stems it depends on.

Fallback path: generate a full mix, pull each stem out with the extract task, then
remake each pulled-out stem with the cover task at high strength.

Every take is saved with a recipe (task, model, prompt, seed, settings and the takes it
listened to), so it can be regenerated, varied or audited.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import audio as au
from . import takes as tk_edit
from .models.base import ACE_TRACKS, GenRequest, GenResult, MusicModel
from .planner import ArrangementPlan, PlannedStem
from .project_store import Project
from .registry import Registry

Progress = Callable[[float, str], None]
SEED_OPTIONS = ("lego_silence", "text2music")


def _noop(_: float, __: str = "") -> None:
    pass


def _sub(progress: Progress, start: float, end: float) -> Progress:
    def inner(frac: float, msg: str = "") -> None:
        progress(start + (end - start) * frac, msg)

    return inner


def stem_caption(stem: PlannedStem, plan: ArrangementPlan) -> str:
    text = f"{stem.prompt}. {plan.caption}" if plan.caption else stem.prompt
    return text[:512]


@dataclass
class BuiltStem:
    name: str
    track_id: str
    take_id: str
    seed: int
    extra_take_ids: dict[str, str]


class StemBuilder:
    def __init__(self, project: Project, model: MusicModel, registry: Registry):
        self.project = project
        self.model = model
        self.registry = registry

    # -- helpers -------------------------------------------------------------------
    def _check(self, task: str) -> str:
        mode = self.project.info()["mode"]
        model_id = self.model.model_id_for(task)
        self.registry.check(model_id, mode, task)
        return model_id

    def _run(self, req: GenRequest, progress: Progress) -> GenResult:
        self._check(req.task)
        return self.model.generate(req, progress)

    def _track_for(self, stem: PlannedStem) -> str:
        for t in self.project.tracks():
            if t["name"] == stem.name:
                return t["id"]
        return self.project.add_track(stem.name, stem.track)

    def _save(
        self,
        track_id: str,
        result: GenResult,
        req: GenRequest,
        *,
        method: str,
        prompt: str,
        context_take_ids: list[str],
        extra_settings: dict[str, Any] | None = None,
        label: str = "",
        make_active: bool = True,
        parent_take_id: str | None = None,
    ) -> str:
        rid = self.project.add_recipe(
            task=req.task,
            method=method,
            model_id=result.model_id,
            prompt=prompt,
            instruction=req.instruction,
            lyrics=req.lyrics,
            seed=result.seed,
            settings={**result.settings, **(extra_settings or {}), "info": result.info},
            context_take_ids=context_take_ids,
        )
        return self.project.add_take(
            track_id, result.audio, recipe_id=rid, label=label, make_active=make_active, parent_take_id=parent_take_id
        )

    def context_mix(self, names: list[str]) -> tuple[np.ndarray, list[str]]:
        """Mix the active takes of the named tracks. Returns the mix and the take ids used."""
        grid = self.project.grid()
        by_name = {t["name"]: t for t in self.project.tracks()}
        stems, take_ids = [], []
        for n in names:
            t = by_name.get(n)
            if t and t["active_take_id"]:
                take_ids.append(t["active_take_id"])
                stems.append(self.project.load_audio(self.project.take(t["active_take_id"])["audio_hash"]))
        if not stems:
            return au.silence(grid.length), []
        return au.mix(stems, grid.length), take_ids

    def _seed(self, i: int, base_seed: int | None) -> int | None:
        return None if base_seed is None else base_seed + i

    # -- default path: layered -----------------------------------------------------
    def make_stem(
        self,
        stem: PlannedStem,
        plan: ArrangementPlan,
        *,
        seed: int | None = None,
        seed_option: str = "lego_silence",
        method: str = "layered",
        parent_take_id: str | None = None,
        progress: Progress = _noop,
    ) -> BuiltStem:
        grid = self.project.grid()
        caption = stem_caption(stem, plan)
        if stem.listens_to:
            ctx, ctx_ids = self.context_mix(stem.listens_to)
            req = GenRequest("lego", caption, grid, track=stem.track, src_audio=ctx, lyrics=stem.lyrics, seed=seed)
        elif seed_option == "text2music":
            # Seed option B: an instrument-only prompt. The plan names Stable Audio 3 for this;
            # until its adapter exists, ACE-Step's text-to-music stands in.
            ctx_ids = []
            solo = f"Solo {stem.track.replace('_', ' ')} only, no other instruments. {caption}"[:512]
            req = GenRequest("text2music", solo, grid, track=stem.track, lyrics=stem.lyrics, seed=seed)
        elif seed_option == "lego_silence":
            ctx_ids = []
            req = GenRequest(
                "lego", caption, grid, track=stem.track, src_audio=au.silence(grid.length), lyrics=stem.lyrics, seed=seed
            )
        else:
            raise ValueError(f"Unknown seed option {seed_option!r}; use one of {SEED_OPTIONS}")
        result = self._run(req, progress)
        track_id = self._track_for(stem)
        take_id = self._save(
            track_id,
            result,
            req,
            method=method,
            prompt=stem.prompt,
            context_take_ids=ctx_ids,
            extra_settings={"listens_to": stem.listens_to, "seed_option": seed_option if not stem.listens_to else None, "caption": caption},
            parent_take_id=parent_take_id,
        )
        return BuiltStem(stem.name, track_id, take_id, result.seed, {})

    def build_layered(
        self,
        plan: ArrangementPlan,
        *,
        seed_option: str = "lego_silence",
        base_seed: int | None = None,
        progress: Progress = _noop,
    ) -> list[BuiltStem]:
        self.project.update(plan=plan.model_dump())
        out = []
        n = len(plan.stems)
        for i, stem in enumerate(plan.stems):
            sub = _sub(progress, i / n, (i + 1) / n)
            sub(0.0, f"Stem {i + 1} of {n}: {stem.name}")
            out.append(self.make_stem(stem, plan, seed=self._seed(i, base_seed), seed_option=seed_option, progress=sub))
        progress(1.0, "All stems made")
        return out

    # -- fallback path: mix -> extract -> cover --------------------------------------
    def build_fallback(
        self,
        plan: ArrangementPlan,
        *,
        cover_strength: float = 0.8,
        base_seed: int | None = None,
        progress: Progress = _noop,
    ) -> list[BuiltStem]:
        self.project.update(plan=plan.model_dump())
        grid = self.project.grid()
        parts = "; ".join(f"{s.track.replace('_', ' ')}: {s.prompt}" for s in plan.stems)
        full_caption = f"{plan.caption}. Instruments: {parts}"[:512]
        lyrics = next((s.lyrics for s in plan.stems if s.track == "vocals" and s.lyrics), "")
        n = len(plan.stems)
        steps = 1 + 2 * n

        progress(0.0, "Generating the full mix")
        mix_req = GenRequest("text2music", full_caption, grid, lyrics=lyrics, seed=self._seed(0, base_seed))
        mix_res = self._run(mix_req, _sub(progress, 0, 1 / steps))
        mix_track = next((t["id"] for t in self.project.tracks() if t["role"] == "mix"), None) or self.project.add_track(
            "full mix (reference)", "mix"
        )
        mix_take = self._save(mix_track, mix_res, mix_req, method="fallback", prompt=full_caption, context_take_ids=[])
        self.project.update_track(mix_track, mute=1)

        out = []
        for i, stem in enumerate(plan.stems):
            track_id = self._track_for(stem)
            a, b = (1 + 2 * i) / steps, (2 + 2 * i) / steps
            progress(a, f"Extracting {stem.name}")
            ex_req = GenRequest("extract", stem_caption(stem, plan), grid, track=stem.track, src_audio=mix_res.audio)
            ex_res = self._run(ex_req, _sub(progress, a, b))
            ex_take = self._save(
                track_id, ex_res, ex_req, method="fallback", prompt=stem.prompt, context_take_ids=[mix_take], label="extracted", make_active=False
            )
            progress(b, f"Remaking {stem.name} with cover")
            cv_req = GenRequest(
                "cover",
                stem_caption(stem, plan),
                grid,
                track=stem.track,
                src_audio=ex_res.audio,
                lyrics=stem.lyrics,
                seed=self._seed(i + 1, base_seed),
                cover_strength=cover_strength,
            )
            cv_res = self._run(cv_req, _sub(progress, b, (3 + 2 * i) / steps))
            cv_take = self._save(
                track_id,
                cv_res,
                cv_req,
                method="fallback",
                prompt=stem.prompt,
                context_take_ids=[ex_take],
                extra_settings={"listens_to": stem.listens_to},
                label="remade",
                parent_take_id=ex_take,
            )
            out.append(BuiltStem(stem.name, track_id, cv_take, cv_res.seed, {"extracted": ex_take}))
        progress(1.0, "All stems made")
        return out

    # -- throw out and re-imagine ---------------------------------------------------
    def regenerate(self, track_id: str, *, prompt: str | None = None, seed: int | None = None, progress: Progress = _noop) -> str:
        """Make a new take for one track, listening to the current versions of the stems
        its last recipe listened to. The new take becomes active; the old one is kept."""
        project = self.project
        plan_data = project.info()["plan"]
        if not plan_data:
            raise ValueError("This project has no arrangement plan yet")
        plan = ArrangementPlan.model_validate(plan_data)
        track = project.track(track_id)
        stem = next((s for s in plan.stems if s.name == track["name"]), None)
        if stem is None:
            stem = PlannedStem(name=track["name"], track=track["role"] if track["role"] in ACE_TRACKS else "synth", prompt=prompt or track["name"])
        listens_to = stem.listens_to
        old_take = track["active_take_id"]
        if old_take:
            rec_id = project.take(old_take)["recipe_id"]
            if rec_id:
                listens_to = project.recipe(rec_id)["settings"].get("listens_to") or listens_to
        stem = stem.model_copy(update={"prompt": prompt or stem.prompt, "listens_to": [n for n in listens_to if n != stem.name]})
        if prompt:
            plan.stems = [stem if s.name == stem.name else s for s in plan.stems]
            project.update(plan=plan.model_dump())
        built = self.make_stem(stem, plan, seed=seed, method="layered", parent_take_id=old_take, progress=progress)
        return built.take_id

    # -- change only some bars ------------------------------------------------------
    def retake_bars(
        self,
        track_id: str,
        start_bar: int,
        end_bar: int,
        *,
        prompt: str | None = None,
        seed: int | None = None,
        crossfade_ms: float = 20.0,
        progress: Progress = _noop,
    ) -> str:
        """Make a new take that changes only bars [start_bar, end_bar) of the track's active
        take, with ACE-Step's repaint task. The bars outside the range are copied back from
        the old take exactly, joined with short crossfades, so only the chosen bars change.
        The new take becomes active; the old one is kept. (The idea comes from Composer's
        "change only some bars".)"""
        project = self.project
        grid = project.grid()
        if not (0 <= start_bar < end_bar <= grid.bars):
            raise ValueError(f"Choose bars inside the song: 1 to {grid.bars}")
        track = project.track(track_id)
        old_take = track["active_take_id"]
        if not old_take:
            raise ValueError("This track has no audio yet, so there are no bars to change")
        old = project.take(old_take)
        src = project.load_audio(old["audio_hash"])
        stem_prompt = prompt
        lyrics = ""
        if old["recipe_id"]:
            old_recipe = project.recipe(old["recipe_id"])
            lyrics = old_recipe["lyrics"]
            if stem_prompt is None:
                stem_prompt = old_recipe["prompt"]
        plan_data = project.info()["plan"]
        caption = stem_prompt or track["name"]
        if plan_data:
            plan = ArrangementPlan.model_validate(plan_data)
            stem = next((s for s in plan.stems if s.name == track["name"]), None)
            if stem is not None:
                caption = stem_caption(stem.model_copy(update={"prompt": stem_prompt or stem.prompt}), plan)
        role = track["role"] if track["role"] in ACE_TRACKS else None
        a_s, b_s = start_bar * grid.seconds_per_bar, end_bar * grid.seconds_per_bar
        req = GenRequest("repaint", caption[:512], grid, track=role, src_audio=src, lyrics=lyrics, seed=seed, repaint_s=(a_s, b_s))
        result = self._run(req, progress)
        new = au.fit_length(result.audio, grid.length)
        fade = int(round(crossfade_ms / 1000 * grid.sample_rate))
        a, b = grid.bar_to_sample(start_bar), grid.bar_to_sample(end_bar)
        boundaries = [x for x in (a, b) if 0 < x < grid.length]
        pieces = ([src] if a > 0 else []) + [new] + ([src] if b < grid.length else [])
        y = tk_edit.splice(pieces, boundaries, fade) if len(pieces) > 1 else new
        ctx, models = tk_edit.source_context(project, [old_take], track_id)
        rid = project.add_recipe(
            task="repaint",
            method="bar_retake",
            model_id=result.model_id,
            prompt=stem_prompt or track["name"],
            instruction=req.instruction,
            lyrics=lyrics,
            seed=result.seed,
            settings={
                **result.settings,
                "info": result.info,
                "caption": caption,
                "crossfade_ms": crossfade_ms,
                "source_take_ids": [old_take],
                "source_model_ids": models,
            },
            bar_range=(start_bar, end_bar),
            context_take_ids=ctx,
        )
        label = f"bars {start_bar + 1}-{end_bar} retake" if end_bar - start_bar > 1 else f"bar {start_bar + 1} retake"
        return project.add_take(track_id, y, recipe_id=rid, parent_take_id=old_take, label=label)
