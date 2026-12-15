"""Milestone 1 test runner.

Runs the comparisons the Phase 1 plan asks for, from one song description:

1. Layered, seed stem made by ACE-Step's lego task over silence (seed option A).
2. Layered, seed stem made from an instrument-only text prompt (seed option B).
3. Fallback: full mix, extract each stem, remake each with cover.
4. Vocals: does the lego vocals layer follow lyrics? And route 1 (cover with lyrics,
   then extract the vocal) for comparison.

Each method gets its own project, so every result can be opened and played in the app.
A report (Markdown and JSON), a listening sheet and plain WAV copies are written to the
output folder.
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
from .models.base import GenRequest, MusicModel
from .pipeline import StemBuilder
from .planner import ArrangementPlan, Planner, PlannedStem
from .project_store import Project, ProjectStore
from .registry import Registry

Progress = Callable[[float, str], None]

DEFAULT_DESCRIPTION = "dusty 90 bpm boom bap with Rhodes and upright bass"
DEFAULT_LYRICS_A = """[verse]
City lights are fading slow
Counting footsteps on the way back home
Every window tells a story
Every corner knows my name"""
DEFAULT_LYRICS_B = """[verse]
Morning rain on the river side
Paper boats and a borrowed bike
Sunday bells across the water
Calling everybody back inside"""

METHODS = {
    "layered_lego": "Layered, seed stem by lego over silence",
    "layered_text": "Layered, seed stem from an instrument-only prompt",
    "fallback": "Fallback: full mix, extract, remake with cover",
}


def _noop(_: float, __: str = "") -> None:
    pass


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in s.lower()).strip("-")


@dataclass
class M1Options:
    description: str = DEFAULT_DESCRIPTION
    bars: int = 8
    bpm: float | None = None
    key: str | None = None
    base_seed: int = 1234
    methods: tuple[str, ...] = tuple(METHODS)
    vocals: bool = True
    lyrics_a: str = DEFAULT_LYRICS_A
    lyrics_b: str = DEFAULT_LYRICS_B
    cover_strength: float = 0.8
    mode: str = "commercial"
    extra: dict[str, Any] = field(default_factory=dict)


class M1Runner:
    def __init__(self, store: ProjectStore, model: MusicModel, planner: Planner, registry: Registry, out_root: Path):
        self.store = store
        self.model = model
        self.planner = planner
        self.registry = registry
        self.out_root = Path(out_root)

    def run(self, opts: M1Options, progress: Progress = _noop) -> dict[str, Any]:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = self.out_root / f"m1-{stamp}"
        out.mkdir(parents=True, exist_ok=True)

        progress(0.01, "Planning the arrangement")
        plan = self.planner.plan(opts.description, bpm=opts.bpm, key=opts.key, bars=opts.bars)
        # Instrument comparison runs without vocals; the vocals test is separate.
        inst_stems = [s for s in plan.stems if s.track not in ("vocals", "backing_vocals")]
        names = [s.name for s in inst_stems]
        inst_stems = [s.model_copy(update={"listens_to": [n for n in s.listens_to if n in names]}) for s in inst_stems]
        inst_plan = plan.model_copy(update={"stems": inst_stems})

        report: dict[str, Any] = {
            "created": stamp,
            "backend": type(self.model).__name__,
            "options": {k: v for k, v in opts.__dict__.items() if k not in ("lyrics_a", "lyrics_b", "extra")},
            "plan": inst_plan.model_dump(),
            "methods": {},
            "vocals": None,
            "output_folder": str(out),
        }
        n_parts = len(opts.methods) + (1 if opts.vocals else 0)
        layered_project: Project | None = None
        for i, method in enumerate(opts.methods):
            if method not in METHODS:
                raise ValueError(f"Unknown method {method!r}; use {list(METHODS)}")
            sub = _sub(progress, 0.03 + 0.95 * i / n_parts, 0.03 + 0.95 * (i + 1) / n_parts)
            result, project = self._run_method(method, inst_plan, opts, out, sub)
            report["methods"][method] = result
            if method.startswith("layered") and layered_project is None:
                layered_project = project
        if opts.vocals:
            sub = _sub(progress, 0.03 + 0.95 * (n_parts - 1) / n_parts, 0.98)
            report["vocals"] = self._vocals_test(inst_plan, opts, out, sub, layered_project)

        report["summary"] = summarise(report)
        (out / "results.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
        write_listening_sheet(out / "listening-sheet.csv", report)
        progress(1.0, f"Report written to {out}")
        return report

    # -- instrument methods ----------------------------------------------------------
    def _run_method(
        self, method: str, plan: ArrangementPlan, opts: M1Options, out: Path, progress: Progress
    ) -> tuple[dict[str, Any], Project]:
        project = self.store.create(
            f"M1 {METHODS[method]}",
            opts.mode,
            bpm=plan.bpm,
            key=plan.key,
            bars=plan.bars,
            beats_per_bar=plan.beats_per_bar,
            sections=[s.model_dump() for s in plan.sections],
        )
        builder = StemBuilder(project, self.model, self.registry)
        t0 = time.monotonic()
        timings: dict[str, float] = {}

        def timed(frac: float, msg: str = "") -> None:
            progress(frac, f"{METHODS[method]}: {msg}")

        if method == "fallback":
            built = builder.build_fallback(plan, cover_strength=opts.cover_strength, base_seed=opts.base_seed, progress=timed)
        else:
            seed_option = "lego_silence" if method == "layered_lego" else "text2music"
            built = []
            n = len(plan.stems)
            for i, stem in enumerate(plan.stems):
                s0 = time.monotonic()
                built.append(
                    builder.make_stem(
                        stem, plan, seed=opts.base_seed + i, seed_option=seed_option, progress=_sub(timed, i / n, (i + 1) / n)
                    )
                )
                timings[stem.name] = round(time.monotonic() - s0, 1)
            project.update(plan=plan.model_dump())
        total_s = round(time.monotonic() - t0, 1)

        grid = project.grid()
        mdir = out / method
        stems_report: dict[str, Any] = {}
        stem_audio = []
        mix_audio = None
        if method == "fallback":
            mix_track = next(t for t in project.tracks() if t["role"] == "mix")
            mix_audio = project.active_audio(mix_track["id"])
            au.write_wav(mdir / "00-generated-full-mix.wav", mix_audio, grid.sample_rate)
        for i, (stem, b) in enumerate(zip(plan.stems, built), start=1):
            x = project.load_audio(project.take(b.take_id)["audio_hash"])
            stem_audio.append(x)
            if method == "fallback":
                context = mix_audio
                ex = project.load_audio(project.take(b.extra_take_ids["extracted"])["audio_hash"])
                au.write_wav(mdir / f"{i:02d}-{_slug(stem.name)}-extracted.wav", ex, grid.sample_rate)
            else:
                context = _context_for(project, stem)
            au.write_wav(mdir / f"{i:02d}-{_slug(stem.name)}.wav", x, grid.sample_rate)
            rep = analysis.stem_report(x, grid, context)
            if method == "fallback":
                rep["similarity_to_extracted"] = round(analysis.similarity(x, ex, grid.sample_rate), 3)
            rep["seconds"] = timings.get(stem.name)
            rep["track"] = stem.track
            rep["listens_to"] = stem.listens_to
            stems_report[stem.name] = rep
        song = au.mix(stem_audio, grid.length)
        au.write_wav(mdir / "99-stems-mixed.wav", song, grid.sample_rate)
        return (
            {
                "label": METHODS[method],
                "project_id": project.id,
                "seconds_total": total_s,
                "stems": stems_report,
                "mix": analysis.stem_report(song, grid),
            },
            project,
        )

    # -- vocals ----------------------------------------------------------------------
    def _vocals_test(
        self, plan: ArrangementPlan, opts: M1Options, out: Path, progress: Progress, source: Project | None
    ) -> dict[str, Any]:
        project = self.store.create(
            "M1 vocals and lyrics test", opts.mode, bpm=plan.bpm, key=plan.key, bars=plan.bars, beats_per_bar=plan.beats_per_bar
        )
        builder = StemBuilder(project, self.model, self.registry)
        grid = project.grid()
        vdir = out / "vocals"

        progress(0.0, "Vocals test: preparing the backing")
        if source is not None:
            for t in source.tracks():
                if t["active_take_id"]:
                    tid = project.add_track(t["name"], t["role"])
                    project.add_take(tid, source.active_audio(t["id"]), label=f"copied from {source.id}")
        else:
            builder.build_layered(plan, base_seed=opts.base_seed, progress=_sub(progress, 0.0, 0.3))
        backing_names = [t["name"] for t in project.tracks()]
        backing, _ = builder.context_mix(backing_names)
        au.write_wav(vdir / "00-backing.wav", backing, grid.sample_rate)

        seed = opts.base_seed + 100
        renders = [
            ("lyrics-a", opts.lyrics_a),
            ("lyrics-a-again", opts.lyrics_a),
            ("lyrics-b", opts.lyrics_b),
            ("no-lyrics", ""),
        ]
        vocals_track = project.add_track("vocals", "vocals")
        audio: dict[str, np.ndarray] = {}
        for i, (label, lyrics) in enumerate(renders):
            progress(0.3 + 0.5 * i / len(renders), f"Vocals test: lego vocals, {label}")
            stem = PlannedStem(
                name="vocals", track="vocals", prompt="lead vocal, clear and up front", listens_to=backing_names, lyrics=lyrics
            )
            b = builder.make_stem(stem, plan, seed=seed, progress=_noop)
            take = project.take(b.take_id)
            project.update_track(vocals_track, active_take_id=b.take_id)
            audio[label] = project.load_audio(take["audio_hash"])
            au.write_wav(vdir / f"{i + 1:02d}-lego-vocals-{label}.wav", audio[label], grid.sample_rate)
        # Keep lyrics A as the active take.
        first = project.takes(vocals_track)[0]["id"]
        project.update_track(vocals_track, active_take_id=first)

        sr = grid.sample_rate
        d_same = analysis.spectral_distance(audio["lyrics-a"], audio["lyrics-a-again"], sr)
        d_ab = analysis.spectral_distance(audio["lyrics-a"], audio["lyrics-b"], sr)
        d_none = analysis.spectral_distance(audio["lyrics-a"], audio["no-lyrics"], sr)
        floor = max(d_same, 0.02)
        lego = {
            "distance_same_lyrics_same_seed": round(d_same, 3),
            "distance_lyrics_a_vs_b": round(d_ab, 3),
            "distance_lyrics_a_vs_none": round(d_none, 3),
            "lyrics_effect_ratio": round(d_ab / floor, 2),
            "levels": {k: analysis.level(v, sr) for k, v in audio.items()},
            "context_similarity": round(analysis.similarity(audio["lyrics-a"], backing, sr), 3),
        }
        silent = lego["levels"]["lyrics-a"]["silent_pct"] > 80
        if silent:
            lego["verdict"] = "The vocals layer came back nearly silent, so it did not sing."
        elif lego["lyrics_effect_ratio"] >= 3:
            lego["verdict"] = (
                "Changing the lyrics changed the vocal well beyond the run-to-run difference, so the layer "
                "probably reads the lyrics. Listen to confirm the words are the right ones and intelligible."
            )
        else:
            lego["verdict"] = (
                "Changing the lyrics changed the vocal about as much as re-running it, so the layer may ignore "
                "the lyrics. Listen to confirm."
            )

        # Route 1: sing over the backing with cover, then pull out only the vocal.
        progress(0.85, "Vocals test: route 1 (cover with lyrics, then extract)")
        caption = f"{plan.caption}. Lead vocal singing the lyrics over this backing"[:512]
        cover_req = GenRequest(
            "cover", caption, grid, src_audio=backing, lyrics=opts.lyrics_a, seed=seed, cover_strength=0.5
        )
        builder._check("cover")
        sung = self.model.generate(cover_req)
        ex_req = GenRequest("extract", "lead vocal", grid, track="vocals", src_audio=sung.audio)
        builder._check("extract")
        ex = self.model.generate(ex_req)
        r1 = project.add_track("vocals (route 1)", "vocals")
        rid = project.add_recipe(
            task="extract",
            method="vocals_route_1",
            model_id=ex.model_id,
            prompt=caption,
            instruction=ex_req.instruction,
            lyrics=opts.lyrics_a,
            seed=sung.seed,
            settings={"cover": sung.settings, "extract": ex.settings},
        )
        project.add_take(r1, ex.audio, recipe_id=rid, label="route 1")
        project.update_track(r1, mute=1)
        au.write_wav(vdir / "05-route1-sung-full-mix.wav", sung.audio, sr)
        au.write_wav(vdir / "06-route1-extracted-vocal.wav", ex.audio, sr)
        (vdir / "lyrics.txt").parent.mkdir(parents=True, exist_ok=True)
        (vdir / "lyrics.txt").write_text(f"Lyrics A\n{opts.lyrics_a}\n\nLyrics B\n{opts.lyrics_b}\n", encoding="utf-8")
        progress(1.0, "Vocals test done")
        return {
            "project_id": project.id,
            "lego": lego,
            "route1": {
                "level": analysis.level(ex.audio, sr),
                "context_similarity": round(analysis.similarity(ex.audio, backing, sr), 3),
            },
        }


def _sub(progress: Progress, a: float, b: float) -> Progress:
    def inner(frac: float, msg: str = "") -> None:
        progress(a + (b - a) * frac, msg)

    return inner


def _context_for(project: Project, stem: PlannedStem) -> np.ndarray | None:
    if not stem.listens_to:
        return None
    grid = project.grid()
    by_name = {t["name"]: t for t in project.tracks()}
    parts = [project.active_audio(by_name[n]["id"]) for n in stem.listens_to if n in by_name]
    parts = [p for p in parts if p is not None]
    return au.mix(parts, grid.length) if parts else None


def _mean(values: list[float | None]) -> float | None:
    v = [x for x in values if x is not None]
    return round(float(np.mean(v)), 2) if v else None


def summarise(report: dict[str, Any]) -> dict[str, Any]:
    rows = {}
    for method, r in report["methods"].items():
        stems = r["stems"].values()
        rows[method] = {
            "label": r["label"],
            "seconds_total": r["seconds_total"],
            "mean_pct_on_grid": _mean([s.get("pct_within_25ms") for s in stems]),
            "mean_context_similarity": _mean([s.get("context_similarity") for s in stems]),
            "stems_tempo_ok": sum(1 for s in stems if s.get("tempo_ok")),
            "stems_tempo_checked": sum(1 for s in stems if s.get("tempo_ok") is not None),
            "stems": len(r["stems"]),
            "mix_tempo_ok": r["mix"].get("tempo_ok"),
        }
    lean = None
    if rows:
        def score(m: str) -> float:
            row = rows[m]
            grid_score = (row["mean_pct_on_grid"] or 0) / 100
            bleed = row["mean_context_similarity"] or 0
            return grid_score + row["stems_tempo_ok"] / max(1, row["stems_tempo_checked"]) - max(0.0, bleed - 0.5)

        lean = max(rows, key=score)
    return {"methods": rows, "objective_lean": lean}


def render_markdown(r: dict[str, Any]) -> str:
    plan = r["plan"]
    lines = [
        "# Milestone 1 test report",
        "",
        f"- Run: {r['created']} with the `{r['backend']}` backend",
        f"- Description: {plan['description']}",
        f"- Grid: {plan['bpm']} BPM, {plan['key']}, {plan['beats_per_bar']}/4, {plan['bars']} bars",
        f"- Planner: {plan['source']}" + (f" ({plan['notes']})" if plan.get("notes") else ""),
        "",
        "The numbers below point your ears at problems. The method is picked by listening.",
        "",
        "## Plan",
        "",
        "| # | Stem | Track | Listens to | Prompt |",
        "|---|------|-------|------------|--------|",
    ]
    for i, s in enumerate(plan["stems"], 1):
        lines.append(f"| {i} | {s['name']} | {s['track']} | {', '.join(s['listens_to']) or 'nothing (seed)'} | {s['prompt']} |")
    lines += ["", "## Instrument methods", ""]
    lines += [
        "| Method | Time (s) | Stems on tempo (of those with enough onsets) | Onsets on grid (mean %) | Similarity to context (mean) | Project |",
        "|--------|----------|----------------------------------------------|-------------------------|------------------------------|---------|",
    ]
    for m, row in r["summary"]["methods"].items():
        lines.append(
            f"| {row['label']} | {row['seconds_total']} | {row['stems_tempo_ok']} of {row['stems_tempo_checked']} | "
            f"{row['mean_pct_on_grid']} | {row['mean_context_similarity']} | `{r['methods'][m]['project_id']}` |"
        )
    for m, res in r["methods"].items():
        lines += ["", f"### {res['label']}", "", "| Stem | RMS dB | Silent % | Tempo est. | On grid % | Context sim. | Seconds |", "|---|---|---|---|---|---|---|"]
        for name, s in res["stems"].items():
            lines.append(
                f"| {name} | {s['rms_db']} | {s['silent_pct']} | {s['tempo_estimate'] or 'n/a'} | {s['pct_within_25ms']} | "
                f"{s.get('context_similarity', '')} | {s.get('seconds') or ''} |"
            )
    if r["summary"]["objective_lean"]:
        lean = r["summary"]["objective_lean"]
        lines += ["", f"Objective lean (numbers only): **{r['methods'][lean]['label']}**."]
    v = r.get("vocals")
    if v:
        lg = v["lego"]
        lines += [
            "",
            "## Vocals and lyrics",
            "",
            f"Project: `{v['project_id']}`. Four lego vocal takes with the same seed: lyrics A, lyrics A again, lyrics B, and no lyrics.",
            "",
            f"- Difference, same lyrics re-run: {lg['distance_same_lyrics_same_seed']}",
            f"- Difference, lyrics A vs B: {lg['distance_lyrics_a_vs_b']}",
            f"- Difference, lyrics A vs none: {lg['distance_lyrics_a_vs_none']}",
            f"- Lyrics effect ratio: {lg['lyrics_effect_ratio']} (3 or more suggests the lyrics are read)",
            f"- Reading: {lg['verdict']}",
            f"- Route 1 (cover with lyrics, then extract the vocal): RMS {v['route1']['level']['rms_db']} dB, "
            f"silent {v['route1']['level']['silent_pct']}%",
        ]
    lines += [
        "",
        "## Decide",
        "",
        "Fill in `listening-sheet.csv`, then record the two decisions Milestone 1 is for:",
        "",
        "- Default method for instruments: layered (seed A or B) or fallback",
        "- Default method for vocals: lego vocals layer, route 1, or YuE (experimental only)",
        "",
    ]
    return "\n".join(lines)


def write_listening_sheet(path: Path, r: dict[str, Any]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "stem", "file", "fits the groove (1-5)", "sound quality (1-5)", "bleed heard (y/n)", "notes"])
        for m, res in r["methods"].items():
            for i, name in enumerate(res["stems"], 1):
                w.writerow([res["label"], name, f"{m}/{i:02d}-{_slug(name)}.wav", "", "", "", ""])
            w.writerow([res["label"], "all stems", f"{m}/99-stems-mixed.wav", "", "", "", ""])
        if r.get("vocals"):
            for i, label in enumerate(["lyrics-a", "lyrics-a-again", "lyrics-b", "no-lyrics"], 1):
                w.writerow(["lego vocals", label, f"vocals/{i:02d}-lego-vocals-{label}.wav", "", "", "", "words heard:"])
            w.writerow(["vocals route 1", "extracted vocal", "vocals/06-route1-extracted-vocal.wav", "", "", "", "words heard:"])
