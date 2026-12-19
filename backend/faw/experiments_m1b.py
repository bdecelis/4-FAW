"""Milestone 1b test runner: score-first stems.

Milestone 1 found that stems built one at a time drift in key and feel, and that the
full-mix fallback kept the best song structure. Milestone 1b tests whether a written
score keeps every stem in one key and on one grid. One score drives four methods:

1. Control: the Milestone 1 fallback (ACE-Step full mix, extract, cover), same key and tempo.
2. Flash song: ACE Music V1 Flash renders the whole song from the score (with lyrics),
   then ACE-Step extracts each stem, vocals included.
3. Guide stems: a rule arranger turns the score into one part per stem; each part is
   rendered plainly (FluidSynth or the built-in synth), then ACE-Step's cover task
   restyles it, at several cover strengths.
4. Route A check: one part (the bass) alone as ABC to Flash, asking for a solo
   instrument, to see whether Flash can render single stems from part scores.

Everything is written to data/experiments/m1b-<date>-<time>/ with a report, a
listening sheet, the score (ABC, JSON, MIDI) and plain WAV files, and each method
gets its own project in the app.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import analysis
from . import audio as au
from .arrange import Part, arrange, part_to_abc, write_midi
from .experiments import DEFAULT_LYRICS_A, _mean, _noop, _slug, _sub
from .models.base import GenRequest, MusicModel
from .models.flash_api import MODEL_ID as FLASH_ID
from .pipeline import StemBuilder, stem_caption
from .planner import ArrangementPlan, Planner, PlannedStem
from .project_store import Grid, Project, ProjectStore
from .registry import Registry
from .render import render_parts
from .score import Key, ScorePlanner, SongScore, check_score, score_to_abc

Progress = Callable[[float, str], None]

DEFAULT_DESCRIPTION = "110 bpm nu-metal with heavy drums, distorted bass, palm-muted guitars, atmospheric synth pads and a male vocal"

METHODS = {
    "flash_song": "Flash song from the score, stems extracted",
    "flash_part": "Route A check: one part alone to Flash",
    "control": "Control: ACE-Step full mix, extract, cover (M1 fallback)",
    "guide_cover": "Guide stems from the score, restyled by ACE-Step cover",
}


@dataclass
class M1bOptions:
    description: str = DEFAULT_DESCRIPTION
    bars: int = 16
    bpm: float | None = None
    key: str | None = None
    base_seed: int = 1234
    methods: tuple[str, ...] = tuple(METHODS)
    vocals: bool = True
    lyrics: str = DEFAULT_LYRICS_A
    cover_strengths: tuple[float, ...] = (0.5, 0.7, 0.9)
    control_cover_strength: float = 0.8
    release_flash: bool = False
    mode: str = "commercial"
    extra: dict[str, Any] = field(default_factory=dict)


class M1bRunner:
    def __init__(
        self,
        store: ProjectStore,
        model: MusicModel,
        flash: Any,
        planner: Planner,
        registry: Registry,
        out_root: Path,
        *,
        fluidsynth: str = "fluidsynth",
        soundfont: str = "",
    ):
        self.store = store
        self.model = model
        self.flash = flash
        self.score_planner = ScorePlanner(planner)
        self.registry = registry
        self.out_root = Path(out_root)
        self.fluidsynth = fluidsynth
        self.soundfont = soundfont

    # -- the whole run ---------------------------------------------------------------
    def acestep_uses(self, opts: M1bOptions) -> list[str]:
        """What this run needs ACE-Step for (empty: it can run without ACE-Step)."""
        names = {
            "flash_song": "extracting the stems from Flash's song",
            "control": "the control method",
            "guide_cover": "restyling the guide stems (the guide_cover method)",
        }
        return [v for k, v in names.items() if k in opts.methods]

    def run(self, opts: M1bOptions, progress: Progress = _noop) -> dict[str, Any]:
        for m in opts.methods:
            if m not in METHODS:
                raise ValueError(f"Unknown method {m!r}; use {list(METHODS)}")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = self.out_root / f"m1b-{stamp}"
        out.mkdir(parents=True, exist_ok=True)

        progress(0.01, "Writing the score")
        lyrics = opts.lyrics if opts.vocals else ""
        score, plan_log = self.score_planner.plan(
            opts.description, bpm=opts.bpm, key=opts.key, bars=opts.bars, lyrics=lyrics, seed=opts.base_seed
        )
        errors, stats = check_score(score)
        plan = score.to_plan(include_vocals=opts.vocals)
        inst_plan = score.to_plan(include_vocals=False)
        parts = arrange(score, plan.stems)
        by_name = {p.name: p for p in parts}
        grid = Grid(bpm=score.bpm, beats_per_bar=score.beats_per_bar, bars=score.bars, sample_rate=48000, key=score.key)

        progress(0.04, "Writing the parts and guide renders")
        sdir = out / "score"
        abc = score_to_abc(score, score.caption[:60])
        (sdir).mkdir(parents=True, exist_ok=True)
        (sdir / "song.abc").write_text(abc, encoding="utf-8")
        (sdir / "song.json").write_text(score.model_dump_json(indent=2), encoding="utf-8")
        (sdir / "check.json").write_text(json.dumps({"errors": errors, "stats": stats, "planner": plan_log}, indent=2), encoding="utf-8")
        write_midi(sdir / "parts.mid", parts, score.bpm, score.beats_per_bar)
        for i, p in enumerate(parts, 1):
            if p.pitched:
                (sdir / f"part-{i:02d}-{_slug(p.name)}.abc").write_text(part_to_abc(p, score), encoding="utf-8")
        guides, renderer = render_parts(parts, grid, fluidsynth=self.fluidsynth, soundfont=self.soundfont, seed=opts.base_seed)
        for i, p in enumerate(parts, 1):
            au.write_wav(out / "guides" / f"{i:02d}-{_slug(p.name)}.wav", guides[p.name], grid.sample_rate)
        au.write_wav(out / "guides" / "99-guides-mixed.wav", au.mix(list(guides.values()), grid.length), grid.sample_rate)

        report: dict[str, Any] = {
            "created": stamp,
            "backend": type(self.model).__name__,
            "flash_backend": type(self.flash).__name__,
            "options": {k: v for k, v in opts.__dict__.items() if k not in ("lyrics", "extra")},
            "score": {
                "key": score.key,
                "bpm": score.bpm,
                "bars": score.bars,
                "beats_per_bar": score.beats_per_bar,
                "chords": score.chords,
                "sections": [s.model_dump() for s in score.sections],
                "source": score.source,
                "notes": score.notes,
                "check_errors": errors,
                "check_stats": stats,
                "planner_attempts": plan_log["attempts"],
                "caption": score.caption,
            },
            "plan": plan.model_dump(),
            "guide_renderer": renderer,
            "methods": {},
            "output_folder": str(out),
        }

        # Run Flash methods first, so Flash can be stopped before ACE-Step's methods.
        order = [m for m in ("flash_song", "flash_part", "control", "guide_cover") if m in opts.methods]
        units = sum(len(opts.cover_strengths) if m == "guide_cover" else 1 for m in order)
        done = 0

        def span() -> Progress:
            nonlocal done
            a = 0.06 + 0.92 * done / max(1, units)
            done += 1
            return _sub(progress, a, 0.06 + 0.92 * done / max(1, units))

        ctx = _Ctx(score=score, plan=plan, inst_plan=inst_plan, parts=by_name, guides=guides, grid=grid, abc=abc, out=out, opts=opts)
        for m in order:
            if m == "flash_song":
                report["methods"][m] = self._flash_song(ctx, span())
            elif m == "flash_part":
                report["methods"][m] = self._flash_part(ctx, span())
            elif m == "control":
                report["methods"][m] = self._control(ctx, span())
            else:
                for s in opts.cover_strengths:
                    key = f"guide_cover_{int(round(s * 100))}"
                    report["methods"][key] = self._guide_cover(ctx, s, key, span())
            if m == "flash_part" or (m == "flash_song" and "flash_part" not in order):
                if opts.release_flash:
                    self.flash.release()

        report["summary"] = summarise(report)
        (out / "results.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
        write_listening_sheet(out / "listening-sheet.csv", report)
        progress(1.0, f"Report written to {out}")
        return report

    # -- helpers -----------------------------------------------------------------------
    def _project(self, name: str, ctx: "_Ctx") -> Project:
        s = ctx.score
        p = self.store.create(
            f"M1b {name}",
            ctx.opts.mode,
            bpm=s.bpm,
            key=s.key,
            bars=s.bars,
            beats_per_bar=s.beats_per_bar,
            sections=[x.model_dump() for x in s.sections],
        )
        p.update(plan=ctx.plan.model_dump())
        return p

    def _flash_render(self, project: Project, ctx: "_Ctx", *, abc: str, caption: str, lyrics: str, parts: list[Part], seed: int, track: str, role: str, progress: Progress) -> tuple[np.ndarray, str, str, dict[str, Any]]:
        self.registry.check(FLASH_ID, project.info()["mode"], "score_render")
        res = self.flash.render(abc=abc, caption=caption, lyrics=lyrics, grid=ctx.grid, seed=seed, parts=parts, progress=progress)
        tid = project.add_track(track, role)
        rid = project.add_recipe(
            task="score_render",
            method="m1b",
            model_id=res.model_id,
            prompt=caption,
            instruction="Follow the ABC score",
            lyrics=lyrics,
            seed=res.seed,
            settings={**res.settings, "score_abc": abc, "info": res.info},
        )
        take = project.add_take(tid, res.audio, recipe_id=rid, label="Flash render")
        return res.audio, tid, take, res.info

    def _metrics(self, x: np.ndarray, ctx: "_Ctx", stem: PlannedStem, *, context: np.ndarray | None, guide: np.ndarray | None) -> dict[str, Any]:
        grid = ctx.grid
        rep = analysis.stem_report(x, grid, context)
        rep["track"] = stem.track
        part = ctx.parts.get(stem.name)
        key = Key(ctx.score.key)
        if stem.track in ("drums", "percussion"):
            if part:
                step = 60.0 / grid.bpm / 4
                rep["drum_onset_f1"] = analysis.onset_f1(x, grid.sample_rate, [n.start * step for n in part.notes])
        else:
            rep["key_fit"] = analysis.key_fit(x, grid.sample_rate, key.scale)
            rep["key_estimate"] = analysis.key_estimate(x, grid.sample_rate)
            rep["key_rank"] = analysis.key_rank(x, grid.sample_rate, key.scale)
            rep["in_key"] = rep["key_rank"] == 1 if rep["key_rank"] is not None else None
            if part and part.notes:
                notes = _part_seconds(part, grid)
                rep.update({f"score_{k}": v for k, v in analysis.score_adherence(x, grid.sample_rate, notes).items()})
                f1 = analysis.basic_pitch_f1(x, grid.sample_rate, notes)
                if f1 is not None:
                    rep["basic_pitch_note_f1"] = f1
        if guide is not None and np.any(guide):
            rep["similarity_to_guide"] = round(analysis.similarity(x, guide, grid.sample_rate), 3)
            rep["bleed_vs_guide"] = analysis.band_bleed(x, guide, grid.sample_rate)
        return rep

    def _finish(self, label: str, project: Project, stems: dict[str, Any], audios: list[np.ndarray], mdir: Path, ctx: "_Ctx", t0: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        song = au.mix(audios, ctx.grid.length) if audios else au.silence(ctx.grid.length)
        au.write_wav(mdir / "99-stems-mixed.wav", song, ctx.grid.sample_rate)
        mix_rep = analysis.stem_report(song, ctx.grid)
        mix_rep["key_estimate"] = analysis.key_estimate(song, ctx.grid.sample_rate)
        mix_rep["key_fit"] = analysis.key_fit(song, ctx.grid.sample_rate, Key(ctx.score.key).scale)
        mix_rep["key_rank"] = analysis.key_rank(song, ctx.grid.sample_rate, Key(ctx.score.key).scale)
        return {
            "label": label,
            "project_id": project.id,
            "seconds_total": round(time.monotonic() - t0, 1),
            "stems": stems,
            "mix": mix_rep,
            **(extra or {}),
        }

    # -- method 2: Flash song, extract ------------------------------------------------
    def _flash_song(self, ctx: "_Ctx", progress: Progress) -> dict[str, Any]:
        t0 = time.monotonic()
        project = self._project("Flash song, extract", ctx)
        mdir = ctx.out / "flash_song"
        stems = ctx.plan.stems
        caption = _full_caption(ctx.plan)
        lyrics = ctx.score.lyrics if ctx.opts.vocals else ""
        flash_parts = [ctx.parts[s.name] for s in stems if s.name in ctx.parts]
        progress(0.0, "Flash song: rendering the score")
        mix, mix_tid, mix_take, info = self._flash_render(
            project, ctx, abc=ctx.abc, caption=caption, lyrics=lyrics, parts=flash_parts, seed=ctx.opts.base_seed,
            track="full mix (Flash)", role="mix", progress=_sub(progress, 0, 0.4),
        )
        project.update_track(mix_tid, mute=1)
        au.write_wav(mdir / "00-flash-full-mix.wav", mix, ctx.grid.sample_rate)
        if info.get("followed_score"):
            (mdir / "flash-followed-score.abc").write_text(info["followed_score"], encoding="utf-8")
        builder = StemBuilder(project, self.model, self.registry)
        out_stems: dict[str, Any] = {}
        audios = []
        for i, st in enumerate(stems, 1):
            progress(0.4 + 0.6 * (i - 1) / len(stems), f"Flash song: extracting {st.name}")
            req = GenRequest("extract", stem_caption(st, ctx.plan), ctx.grid, track=st.track, src_audio=mix)
            res = builder._run(req, _noop)
            tid = builder._track_for(st)
            builder._save(tid, res, req, method="m1b_flash_extract", prompt=st.prompt, context_take_ids=[mix_take], label="extracted")
            au.write_wav(mdir / f"{i:02d}-{_slug(st.name)}.wav", res.audio, ctx.grid.sample_rate)
            out_stems[st.name] = self._metrics(res.audio, ctx, st, context=mix, guide=None)
            if st.track not in ("vocals", "backing_vocals"):
                audios.append(res.audio)
            else:
                out_stems[st.name]["vocal"] = True
        mix_metrics = {
            "flash_mix_key_estimate": analysis.key_estimate(mix, ctx.grid.sample_rate),
            "flash_mix_key_fit": analysis.key_fit(mix, ctx.grid.sample_rate, Key(ctx.score.key).scale),
            "flash_mix_adherence_to_melody": analysis.score_adherence(
                mix, ctx.grid.sample_rate, _melody_seconds(ctx.score, ctx.grid)
            ).get("margin"),
        }
        return self._finish(METHODS["flash_song"], project, out_stems, audios, mdir, ctx, t0, {"flash": mix_metrics})

    # -- method 4: route A check -------------------------------------------------------
    def _flash_part(self, ctx: "_Ctx", progress: Progress) -> dict[str, Any]:
        t0 = time.monotonic()
        project = self._project("Route A check", ctx)
        mdir = ctx.out / "flash_part"
        st = next((s for s in ctx.inst_plan.stems if s.track == "bass"), None) or next(
            (s for s in ctx.inst_plan.stems if ctx.parts.get(s.name) and ctx.parts[s.name].pitched), None
        )
        if st is None:
            return {"label": METHODS["flash_part"], "project_id": project.id, "seconds_total": 0, "stems": {}, "mix": {}, "skipped": "no pitched part"}
        part = ctx.parts[st.name]
        abc = part_to_abc(part, ctx.score)
        (mdir).mkdir(parents=True, exist_ok=True)
        (mdir / f"{_slug(st.name)}.abc").write_text(abc, encoding="utf-8")
        caption = f"Solo {st.track.replace('_', ' ')} only, no drums, no other instruments, no vocals. {st.prompt}"[:512]
        x, _, _, _ = self._flash_render(
            project, ctx, abc=abc, caption=caption, lyrics="", parts=[part], seed=ctx.opts.base_seed + 50,
            track=st.name, role=st.track, progress=progress,
        )
        au.write_wav(mdir / f"01-{_slug(st.name)}.wav", x, ctx.grid.sample_rate)
        stems = {st.name: self._metrics(x, ctx, st, context=None, guide=ctx.guides.get(st.name))}
        return self._finish(METHODS["flash_part"], project, stems, [x], mdir, ctx, t0, {"part": st.name})

    # -- method 1: control --------------------------------------------------------------
    def _control(self, ctx: "_Ctx", progress: Progress) -> dict[str, Any]:
        t0 = time.monotonic()
        project = self._project("Control (M1 fallback)", ctx)
        mdir = ctx.out / "control"
        builder = StemBuilder(project, self.model, self.registry)
        built = builder.build_fallback(ctx.inst_plan, cover_strength=ctx.opts.control_cover_strength, base_seed=ctx.opts.base_seed, progress=progress)
        mix_track = next(t for t in project.tracks() if t["role"] == "mix")
        mix = project.active_audio(mix_track["id"])
        au.write_wav(mdir / "00-generated-full-mix.wav", mix, ctx.grid.sample_rate)
        stems, audios = {}, []
        for i, (st, b) in enumerate(zip(ctx.inst_plan.stems, built), 1):
            x = project.load_audio(project.take(b.take_id)["audio_hash"])
            audios.append(x)
            au.write_wav(mdir / f"{i:02d}-{_slug(st.name)}.wav", x, ctx.grid.sample_rate)
            stems[st.name] = self._metrics(x, ctx, st, context=mix, guide=None)
        return self._finish(METHODS["control"], project, stems, audios, mdir, ctx, t0)

    # -- method 3: guide stems + cover ----------------------------------------------------
    def _guide_cover(self, ctx: "_Ctx", strength: float, key: str, progress: Progress) -> dict[str, Any]:
        t0 = time.monotonic()
        label = f"{METHODS['guide_cover']} at {strength:.1f}"
        project = self._project(f"Guide stems, cover {strength:.1f}", ctx)
        mdir = ctx.out / key
        builder = StemBuilder(project, self.model, self.registry)
        stems, audios = {}, []
        n = len(ctx.inst_plan.stems)
        for i, st in enumerate(ctx.inst_plan.stems, 1):
            guide = ctx.guides.get(st.name)
            if guide is None:
                continue
            progress((i - 1) / n, f"Guide cover {strength:.1f}: {st.name}")
            tid = builder._track_for(st)
            gid = project.add_take(tid, guide, label="guide render", make_active=False)
            caption = stem_caption(st, ctx.plan)
            req = GenRequest(
                "cover", caption, ctx.grid, track=st.track, src_audio=guide, seed=ctx.opts.base_seed + i, cover_strength=strength
            )
            res = builder._run(req, _sub(progress, (i - 1) / n, i / n))
            builder._save(
                tid, res, req, method="m1b_guide_cover", prompt=st.prompt, context_take_ids=[gid],
                extra_settings={"cover_strength": strength}, label=f"cover {strength:.1f}", parent_take_id=gid,
            )
            au.write_wav(mdir / f"{i:02d}-{_slug(st.name)}.wav", res.audio, ctx.grid.sample_rate)
            audios.append(res.audio)
            stems[st.name] = self._metrics(res.audio, ctx, st, context=None, guide=guide)
        return self._finish(label, project, stems, audios, mdir, ctx, t0, {"cover_strength": strength})


@dataclass
class _Ctx:
    score: SongScore
    plan: ArrangementPlan
    inst_plan: ArrangementPlan
    parts: dict[str, Part]
    guides: dict[str, np.ndarray]
    grid: Grid
    abc: str
    out: Path
    opts: M1bOptions


def _full_caption(plan: ArrangementPlan) -> str:
    parts = "; ".join(f"{s.track.replace('_', ' ')}: {s.prompt}" for s in plan.stems)
    return f"{plan.caption}. Instruments: {parts}"[:1000]


def _part_seconds(part: Part, grid: Grid) -> list[tuple[float, float, int]]:
    step = 60.0 / grid.bpm / 4
    return [(n.start * step, (n.start + n.dur) * step, n.pitch) for n in part.notes]


def _melody_seconds(score: SongScore, grid: Grid) -> list[tuple[float, float, int]]:
    step = 60.0 / grid.bpm / 4
    spb = score.steps_per_bar
    return [((n.bar * spb + n.start) * step, (n.bar * spb + n.start + n.dur) * step, n.pitch) for n in score.melody]


# -- report --------------------------------------------------------------------------------


def summarise(report: dict[str, Any]) -> dict[str, Any]:
    rows = {}
    for m, r in report["methods"].items():
        st = [s for s in r["stems"].values() if not s.get("vocal")]
        pitched = [s for s in st if "key_fit" in s]
        rows[m] = {
            "label": r["label"],
            "seconds_total": r["seconds_total"],
            "stems": len(st),
            "stems_in_key": sum(1 for s in pitched if s.get("in_key")),
            "stems_pitched": len(pitched),
            "mean_key_fit": _mean([s.get("key_fit") for s in pitched]),
            "mean_score_margin": _mean([s.get("score_margin") for s in pitched]),
            "drum_onset_f1": _mean([s.get("drum_onset_f1") for s in st]),
            "mean_bleed_vs_guide": _mean([s.get("bleed_vs_guide") for s in st]),
            "stems_tempo_ok": sum(1 for s in st if s.get("tempo_ok")),
            "stems_tempo_checked": sum(1 for s in st if s.get("tempo_ok") is not None),
            "mean_pct_on_grid": _mean([s.get("pct_within_25ms") for s in st]),
            "mix_key": r.get("mix", {}).get("key_estimate"),
            "mix_key_rank": r.get("mix", {}).get("key_rank"),
        }
    return {"methods": rows}


def _fmt(v: Any) -> str:
    return "n/a" if v is None else str(v)


def render_markdown(r: dict[str, Any]) -> str:
    sc = r["score"]
    lines = [
        "# Milestone 1b test report: score-first stems",
        "",
        f"- Run: {r['created']} with `{r['backend']}` (ACE-Step) and `{r['flash_backend']}` (Flash)",
        f"- Description: {r['plan']['description']}",
        f"- Score: {sc['bpm']} BPM, {sc['key']}, {sc['beats_per_bar']}/4, {sc['bars']} bars, written by {sc['source']}"
        + (f" ({sc['notes']})" if sc.get("notes") else ""),
        f"- Theory check: {'passed' if not sc['check_errors'] else str(len(sc['check_errors'])) + ' problems'}; "
        f"melody {_fmt(sc['check_stats'].get('pct_melody_in_scale'))}% in the key, "
        f"{_fmt(sc['check_stats'].get('pct_chord_tones_on_beats'))}% chord tones on beats; "
        f"language model tries: {len(sc['planner_attempts']) or 'none (rule score)'}",
        f"- Guide renders: {r['guide_renderer']}",
        "",
        "The numbers point your ears at problems. The method is picked by listening.",
        "",
        "## Score",
        "",
        "Chords per bar: " + " ".join(sc["chords"]),
        "",
        "Files: `score/song.abc` (lead sheet), `score/parts.mid` (every part), `score/part-*.abc`, `guides/*.wav`.",
        "",
        "## Methods",
        "",
        "| Method | Time (s) | Stems in key | Key fit (mean) | Follows its part (margin) | Drums on the written hits (F1) | Bleed vs guide | Stems on tempo | Mix: key rank (key est.) | Project |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m, row in r["summary"]["methods"].items():
        lines.append(
            f"| {row['label']} | {row['seconds_total']} | {row['stems_in_key']} of {row['stems_pitched']} | {_fmt(row['mean_key_fit'])} | "
            f"{_fmt(row['mean_score_margin'])} | {_fmt(row['drum_onset_f1'])} | {_fmt(row['mean_bleed_vs_guide'])} | "
            f"{row['stems_tempo_ok']} of {row['stems_tempo_checked']} | {_fmt(row['mix_key_rank'])} ({_fmt(row['mix_key'])}) | `{r['methods'][m]['project_id']}` |"
        )
    for m, res in r["methods"].items():
        lines += [
            "",
            f"### {res['label']}",
            "",
            "| Stem | RMS dB | Key rank | Key fit | Key est. | Margin | Note F1 | Drum F1 | Tempo est. | On grid % | Bleed | Context sim. |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, s in res["stems"].items():
            lines.append(
                f"| {name} | {s.get('rms_db')} | {_fmt(s.get('key_rank'))} | {_fmt(s.get('key_fit'))} | {_fmt(s.get('key_estimate'))} | {_fmt(s.get('score_margin'))} | "
                f"{_fmt(s.get('basic_pitch_note_f1'))} | {_fmt(s.get('drum_onset_f1'))} | {_fmt(s.get('tempo_estimate'))} | "
                f"{_fmt(s.get('pct_within_25ms'))} | {_fmt(s.get('bleed_vs_guide'))} | {_fmt(s.get('context_similarity'))} |"
            )
        if res.get("flash"):
            f = res["flash"]
            lines.append("")
            lines.append(
                f"Flash full mix: key estimate {_fmt(f['flash_mix_key_estimate'])}, key fit {_fmt(f['flash_mix_key_fit'])}, "
                f"follows the melody (margin) {_fmt(f['flash_mix_adherence_to_melody'])}."
            )
        if res.get("skipped"):
            lines.append(f"\nSkipped: {res['skipped']}.")
    lines += [
        "",
        "## How to read the numbers",
        "",
        "- **Key rank:** 1 means the score's key fits the stem better than any of the other 11 keys of the same kind; 2 or more means another key fits better.",
        "- **Stems in key:** pitched stems whose notes fit the score's scale better than any of the other 11 keys of the same kind. Overtones lower every key's fit alike, so this is the fairer test for a bass line or power chords.",
        "- **Key fit:** share of a stem's pitched energy inside the key's scale. Random notes score about 0.58. Overtones pull single instruments down, so compare methods with each other rather than with a fixed mark.",
        "- **Key est.:** a general key guess from the stem alone. On one instrument it often lands on a neighbouring key that shares most of the notes; treat it as a hint.",
        "- **Margin:** how much better the stem's pitches match its written part than the same part moved a tritone away. Above 0.1 means it follows the notes; near 0 means it doesn't.",
        "- **Note F1:** only when Basic Pitch is installed: share of written notes heard at the right time and pitch.",
        "- **Drum F1:** the drum stem's hits against the written drum hits, within 50 ms.",
        "- **Bleed vs guide:** share of the stem's energy in frequency bands where its guide is silent. High values suggest the model added other instruments.",
        "- **Tempo:** counted as right at the score's tempo, or half or double it.",
        "",
        "## Decide",
        "",
        "Fill in `listening-sheet.csv`, then record:",
        "",
        "- Default instrument method: control, Flash song (extract), or guide stems with cover (and which strength)",
        "- Whether Flash's vocals are clear enough to be the default vocal route",
        "- Whether route A (part scores straight to Flash) is worth pursuing",
        "",
    ]
    return "\n".join(lines)


def write_listening_sheet(path: Path, r: dict[str, Any]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["method", "stem", "file", "same key as the rest (y/n)", "groove (straight/syncopated)", "sound quality (1-5)", "bleed heard (y/n)", "words clear (y/n, vocals)", "notes"]
        )
        w.writerow(["guides", "all parts", "guides/99-guides-mixed.wav", "", "", "", "", "", "what the score sounds like"])
        for m, res in r["methods"].items():
            for i, name in enumerate(res["stems"], 1):
                prefix = "01" if m == "flash_part" else f"{i:02d}"
                w.writerow([res["label"], name, f"{m}/{prefix}-{_slug(name)}.wav", "", "", "", "", "" if res["stems"][name].get("vocal") else "-", ""])
            if m == "flash_song":
                w.writerow([res["label"], "Flash full mix", f"{m}/00-flash-full-mix.wav", "", "", "", "-", "", ""])
            w.writerow([res["label"], "all stems", f"{m}/99-stems-mixed.wav", "", "", "", "-", "-", ""])
