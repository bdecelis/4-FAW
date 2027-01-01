"""Runs a flow step by step and keeps each step's result.

Every step's result is stored under ``<data>/flow-cache/<key>/``, where the key comes
from the step's type, model, options and the keys of the steps feeding it
(``flow.node_keys``). A step whose key already has a result is reused, so after you
change one step only that step and the ones after it run again. A step that fails stops
only the steps after it; other branches still run.

The steps reuse Milestone 1c's code: the score writer and lyric setter, the guide
renderer, the Flash adapter, the separators, ACE-Step's extract and cover tasks and the
MIDI-based clean-up.
"""

from __future__ import annotations

import json
import shutil
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import audio as au
from . import cleanup
from .arrange import Part, arrange
from .experiments import _slug
from .experiments_m1b import _full_caption, _melody_seconds, _part_seconds
from .experiments_m1c import VOCAL_CAPTION
from .flow import CATALOG, Flow, FlowError, check_flow, model_tasks, node_keys, node_model, node_options, topo_order
from .lyrics import INSTRUMENTAL_CAPTION, INSTRUMENTAL_LYRICS, apply_lyrics, flash_score_abc, is_sung, lyrics_for_flash
from .midi import read_midi, score_from_midi, write_song_midi
from .models.base import GenRequest
from .planner import PlannedStem
from .project_store import Grid
from .registry import Registry
from .render import render_parts
from .score import ScorePlanner, SongScore, rule_score

Progress = Callable[[float, str], None]
StatusFn = Callable[[str, dict[str, Any]], None]
SR = 48000
VOCAL_TRACKS = ("vocals", "backing_vocals")
# Ollama model names for the language models in the registry.
LLM_NAMES = {"gpt-oss-20b": "gpt-oss:20b", "devstral-24b": "devstral:24b"}


def _noop(*_: Any) -> None:
    pass


class StepError(RuntimeError):
    """A step that can't run, with a message for the person (what to set up or change)."""


# -- values that travel along the wires ------------------------------------------------------


@dataclass
class Song:
    """The MIDI master: the score (sections, chords, melody, lyrics, stems) and its parts."""

    score: SongScore
    parts: list[Part]
    midi_path: Path

    @property
    def grid(self) -> Grid:
        s = self.score
        return Grid(bpm=s.bpm, beats_per_bar=s.beats_per_bar, bars=s.bars, sample_rate=SR, key=s.key)

    def stem_info(self, name: str) -> PlannedStem | None:
        return next((s for s in self.score.stems if s.name == name), None)

    def vocal_stem(self) -> PlannedStem | None:
        return next((s for s in self.score.stems if s.track == "vocals"), None)


@dataclass
class Outputs:
    values: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)


# -- the cache -----------------------------------------------------------------------------------


class FlowCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def folder(self, key: str) -> Path:
        if not key.isalnum():
            raise ValueError("bad key")
        return self.root / key

    def has(self, key: str) -> bool:
        return (self.folder(key) / "outputs.json").is_file()

    def file(self, key: str, rel: str) -> Path:
        base = self.folder(key).resolve()
        p = (base / rel).resolve()
        if base not in p.parents or not p.is_file():
            raise FileNotFoundError(rel)
        return p

    def save(self, key: str, node_type: str, out: Outputs, ports: dict[str, str]) -> dict[str, Any]:
        """Write a step's outputs; returns the index stored in outputs.json."""
        final = self.folder(key)
        tmp = final.with_name(final.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        index: dict[str, Any] = {"node_type": node_type, "ports": {}, "notes": out.notes, "info": out.info, "created": time.time()}
        for port, value in out.values.items():
            kind = ports[port]
            if kind == "lyrics":
                index["ports"][port] = {"type": kind, "text": value}
            elif kind == "midi":
                d = tmp / port
                d.mkdir()
                shutil.copyfile(value.midi_path, d / "song.mid")
                (d / "song.json").write_text(value.score.model_dump_json(indent=2), encoding="utf-8")
                (d / "lyrics.txt").write_text(value.score.lyrics, encoding="utf-8")
                index["ports"][port] = {"type": kind, "files": [{"name": "song.mid", "file": f"{port}/song.mid"}]}
            elif kind in ("mix", "stem"):
                au.write_wav(tmp / f"{port}.wav", value, SR)
                index["ports"][port] = {"type": kind, "files": [{"name": port, "file": f"{port}.wav"}]}
            elif kind == "stems":
                files = []
                for i, (name, x) in enumerate(value.items(), 1):
                    rel = f"{port}/{i:02d}-{_slug(name)}.wav"
                    au.write_wav(tmp / rel, x, SR)
                    files.append({"name": name, "file": rel})
                index["ports"][port] = {"type": kind, "files": files}
        (tmp / "outputs.json").write_text(json.dumps(index, indent=2, default=str), encoding="utf-8")
        shutil.rmtree(final, ignore_errors=True)
        tmp.replace(final)
        return index

    def index(self, key: str) -> dict[str, Any]:
        return json.loads((self.folder(key) / "outputs.json").read_text(encoding="utf-8"))

    def load(self, key: str, port: str, length: int | None = None) -> Any:
        meta = self.index(key)["ports"][port]
        d = self.folder(key)
        kind = meta["type"]
        if kind == "lyrics":
            return meta["text"]
        if kind == "midi":
            score = SongScore.model_validate_json((d / port / "song.json").read_text(encoding="utf-8"))
            path = d / port / "song.mid"
            return Song(score, _parts_from_midi(path, score), path)
        if kind in ("mix", "stem"):
            x = au.read_audio(d / meta["files"][0]["file"], SR)
            return au.fit_length(x, length) if length else x
        if kind == "stems":
            out = {}
            for f in meta["files"]:
                x = au.read_audio(d / f["file"], SR)
                out[f["name"]] = au.fit_length(x, length) if length else x
            return out
        raise ValueError(kind)


def _parts_from_midi(path: Path, score: SongScore) -> list[Part]:
    tracks = {s.name: s.track for s in score.stems}
    parts = []
    for p in read_midi(path).parts:
        if p.name in tracks:
            p.track = tracks[p.name]
        parts.append(p)
    return parts


# -- the runner --------------------------------------------------------------------------------


class FlowRunner:
    def __init__(
        self,
        settings: Any,
        registry: Registry,
        *,
        model: Any = None,
        planner: Any = None,
        flash_factory: Callable[[Any], Any] | None = None,
        separator_factory: Callable[[str, str], Any] | None = None,
        cache_dir: Path | None = None,
    ):
        from .models import get_music_model
        from .planner import Planner

        self.s = settings
        self.registry = registry
        self.model = model or get_music_model(settings)
        self.planner = planner or Planner(settings)
        self._flash_factory = flash_factory
        self._separator_factory = separator_factory
        self.cache = FlowCache(cache_dir or Path(settings.data_dir) / "flow-cache")
        self.work = self.cache.root / "_work"

    @property
    def backend(self) -> str:
        return "real" if self.s.backend == "real" else "mock"

    # -- planning: what would run ---------------------------------------------------------------
    def preview(self, flow: Flow, mode: str) -> dict[str, Any]:
        """Problems, run order and, per step, its key and whether a result is kept."""
        problems = check_flow(flow, self.registry, mode)
        out: dict[str, Any] = {"problems": [p.to_dict() for p in problems], "order": [], "nodes": {}}
        try:
            order = topo_order(flow)
            keys = node_keys(flow, backend=self.backend)
        except (FlowError, ValueError, KeyError):
            return out
        out["order"] = order
        for nid in order:
            k = keys[nid]
            out["nodes"][nid] = {"key": k, "cached": self.cache.has(k)}
            if self.cache.has(k):
                out["nodes"][nid]["outputs"] = self._files(k)
        return out

    def _files(self, key: str) -> dict[str, Any]:
        idx = self.cache.index(key)
        return {port: [{"name": f["name"], "url": f"{key}/{f['file']}"} for f in meta.get("files", [])] for port, meta in idx["ports"].items()} | {
            "_notes": idx.get("notes", [])
        }

    # -- running ------------------------------------------------------------------------------
    def run(self, flow: Flow, mode: str, progress: Progress = _noop, *, status: StatusFn = _noop, force: set[str] | None = None) -> dict[str, Any]:
        problems = check_flow(flow, self.registry, mode)
        if problems:
            raise FlowError(problems)
        force = set(force or ())
        order = topo_order(flow)
        keys = node_keys(flow, backend=self.backend)
        # Forcing a step also reruns everything after it.
        for nid in order:
            if any(e.source in force for e in flow.edges if e.target == nid):
                force.add(nid)
        result: dict[str, Any] = {"mode": mode, "backend": self.backend, "order": order, "nodes": {}, "started": time.time()}
        failed: set[str] = set()
        values: dict[tuple[str, str], Any] = {}
        to_run = [nid for nid in order if nid in force or not self.cache.has(keys[nid])]
        need: set[str] = set()  # steps whose cached results the steps to run will read
        for nid in to_run:
            need |= {e.source for e in flow.edges if e.target == nid}
        total = max(1, len(to_run))
        done_runs = 0
        for nid in order:
            node = flow.node(nid)
            step = CATALOG[node.type]
            key = keys[nid]
            rec: dict[str, Any] = {"key": key, "type": node.type, "label": node.label or step.label, "model": node_model(node)}
            result["nodes"][nid] = rec
            ins = flow.inputs_of(nid)
            if any(e.source in failed for e in ins.values()):
                rec["status"] = "skipped"
                rec["error"] = "An earlier step failed"
                failed.add(nid)
                status(nid, rec)
                continue
            if nid not in to_run:
                rec["status"] = "reused"
                rec["outputs"] = self._files(key)
                status(nid, rec)
                continue
            rec["status"] = "running"
            status(nid, rec)
            base = done_runs / total
            sub = lambda f, m="", _b=base, _l=rec["label"]: progress(_b + f / total, f"{_l}: {m}" if m else _l)  # noqa: E731
            sub(0.0, "starting")
            t0 = time.monotonic()
            try:
                inputs = {port: self._value(values, keys, e.source, e.source_port, flow) for port, e in ins.items()}
                out = self._run_step(node, inputs, mode, sub)
                ports = {p.name: p.type for p in step.outputs}
                self.cache.save(key, node.type, out, ports)
                for port, v in out.values.items():
                    values[(nid, port)] = v
                rec["status"] = "ran"
                rec["notes"] = out.notes
                rec["outputs"] = self._files(key)
            except Exception as e:  # noqa: BLE001  (one failed step must not hide the others)
                failed.add(nid)
                rec["status"] = "failed"
                rec["error"] = str(e) if isinstance(e, StepError) else f"{type(e).__name__}: {e}"
                if not isinstance(e, StepError):
                    traceback.print_exc()
            rec["seconds"] = round(time.monotonic() - t0, 1)
            done_runs += 1
            status(nid, rec)
        shutil.rmtree(self.work, ignore_errors=True)
        result["seconds"] = round(time.time() - result["started"], 1)
        result["ran"] = [n for n, r in result["nodes"].items() if r["status"] == "ran"]
        result["reused"] = [n for n, r in result["nodes"].items() if r["status"] == "reused"]
        result["failed"] = [n for n, r in result["nodes"].items() if r["status"] in ("failed", "skipped")]
        progress(1.0, f"Flow done: {len(result['ran'])} ran, {len(result['reused'])} reused, {len(result['failed'])} failed or skipped")
        return result

    def _value(self, values: dict[tuple[str, str], Any], keys: dict[str, str], src: str, port: str, flow: Flow) -> Any:
        if (src, port) not in values:
            length = None
            song = next((v for v in values.values() if isinstance(v, Song)), None)
            if song is not None:
                length = song.grid.length
            values[(src, port)] = self.cache.load(keys[src], port, length)
        return values[(src, port)]

    # -- the steps --------------------------------------------------------------------------------
    def _run_step(self, node: Any, inputs: dict[str, Any], mode: str, progress: Progress) -> Outputs:
        opts = node_options(node)
        model_id = node_model(node)
        step = CATALOG[node.type]
        if model_id:
            entry = self.registry.check(model_id, mode, model_tasks(step, model_id))
            if entry.tier == "non_commercial":
                note = f"{entry.name} is non-commercial ({entry.licence.split(' (')[0]}): what it makes is not for music you sell."
            else:
                note = ""
        else:
            note = ""
        fn = getattr(self, f"_step_{node.type}")
        out: Outputs = fn(inputs, opts, model_id, mode, progress)
        if note:
            out.notes.insert(0, note)
        if self.backend == "mock" and model_id:
            out.notes.append("Test mode: no real models ran; the audio is simulated.")
        out.info.setdefault("model", model_id)
        return out

    def _step_lyrics(self, inputs, opts, model_id, mode, progress) -> Outputs:
        return Outputs({"lyrics": opts["text"]})

    def _step_write_song(self, inputs, opts, model_id, mode, progress) -> Outputs:
        notes: list[str] = []
        lyrics = inputs.get("lyrics") or ""
        work = self.work / f"song-{time.monotonic_ns()}"
        work.mkdir(parents=True, exist_ok=True)
        path = work / "song.mid"
        if opts["midi_file"]:
            src = Path(opts["midi_file"])
            if not src.is_file():
                raise StepError(f"No MIDI file at {src}")
            progress(0.2, f"reading {src.name}")
            score, _ = score_from_midi(read_midi(src), opts["description"])
            shutil.copyfile(src, path)
            notes.append(f"Read from {src.name}; the writing settings were not used.")
        else:
            progress(0.1, "writing the chords and parts")
            key = opts["key"].strip() or None
            if model_id == "rule-planner" or self.backend == "mock":
                score = rule_score(opts["description"], bpm=opts["bpm"], key=key, bars=opts["bars"], lyrics=lyrics, seed=opts["seed"])
                log: dict[str, Any] = {"used": "rule-score"}
            else:
                planner = self.planner
                want = LLM_NAMES.get(model_id or "", "")
                if want and want.split(":")[0] not in self.s.llm_model:
                    from .planner import Planner

                    planner = Planner(replace(self.s, llm_model=want))
                score, log = ScorePlanner(planner).plan(opts["description"], bpm=opts["bpm"], key=key, bars=opts["bars"], lyrics=lyrics, seed=opts["seed"])
            if log.get("used") == "rule-score" and model_id not in ("rule-planner", None) and self.backend == "real":
                notes.append(score.notes or "The language model's lead sheet failed the theory check, so the rule-based score was used.")
            if lyrics.strip():
                progress(0.5, "setting the lyrics")
                score, _ = apply_lyrics(score, lyrics, seed=opts["seed"], bars_per_line=opts["bars_per_line"], intro_bars=opts["intro_bars"], outro_bars=opts["outro_bars"])
                if score.lyrics and not any(s.track == "vocals" for s in score.stems):
                    score = score.model_copy(update={"stems": score.stems + [PlannedStem(name="vocals", track="vocals", prompt="lead vocal, clear and up front")]})
            write_song_midi(path, score, arrange(score, score.stems))
        parts = _parts_from_midi(path, score)
        progress(1.0, "done")
        return Outputs({"midi": Song(score, parts, path)}, notes, {"bpm": score.bpm, "key": score.key, "bars": score.bars})

    def _step_change_tempo(self, inputs, opts, model_id, mode, progress) -> Outputs:
        from .retime import RetimeError, retime

        song: Song = inputs["midi"]
        if opts["bpm"] is None:
            raise StepError("Set the new tempo (BPM) on the Change the tempo step.")
        try:
            res = retime(song.score, song.parts, opts["bpm"], rewrite_parts=opts["rewrite_parts"])
        except RetimeError as e:
            raise StepError(str(e)) from e
        work = self.work / f"song-{time.monotonic_ns()}"
        work.mkdir(parents=True, exist_ok=True)
        path = work / "song.mid"
        write_song_midi(path, res.score, res.parts)
        parts = _parts_from_midi(path, res.score)
        progress(1.0, "done")
        info = {"bpm": res.bpm, "old_bpm": res.old_bpm, "note_factor": res.factor, "bars": res.score.bars}
        return Outputs({"midi": Song(res.score, parts, path)}, res.notes, info)

    def _step_render_guides(self, inputs, opts, model_id, mode, progress) -> Outputs:
        song: Song = inputs["midi"]
        parts = [p for p in song.parts if p.notes and (opts["include_vocal"] or p.track not in VOCAL_TRACKS)]
        progress(0.1, f"{len(parts)} parts")
        guides, renderer = render_parts(parts, song.grid, fluidsynth=self.s.fluidsynth, soundfont=self.s.soundfont, seed=opts["seed"])
        notes = [] if "fluidsynth" in renderer else ["FluidSynth or a SoundFont isn't set up, so the built-in synth played the guides (FAW_FLUIDSYNTH, FAW_SOUNDFONT)."]
        return Outputs({"guides": guides}, notes, {"renderer": renderer})

    def _flash(self, speed: str) -> Any:
        if self._flash_factory is not None:
            return self._flash_factory(speed)
        from .models.flash_api import get_flash_model

        return get_flash_model(replace(self.s, flash_lm_backend=speed))

    def _step_flash_song(self, inputs, opts, model_id, mode, progress) -> Outputs:
        song: Song = inputs["midi"]
        grid = song.grid
        if opts["reuse_wav"]:
            src = Path(opts["reuse_wav"])
            if not src.is_file():
                raise StepError(f"No Flash song at {src}")
            return Outputs({"song": au.fit_length(au.read_audio(src, SR), grid.length)}, [f"Reused {src.name}; Flash didn't render again."])
        instrumental = True if opts["instrumental"] else None  # None: instrumental when nothing is sung
        lyrics = lyrics_for_flash(song.score, instrumental)
        sung = lyrics != INSTRUMENTAL_LYRICS
        plan = song.score.to_plan(include_vocals=sung)
        caption = (_full_caption(plan) + ". " + VOCAL_CAPTION)[:1000] if sung else (_full_caption(plan) + ". " + INSTRUMENTAL_CAPTION)[:1000]
        abc = flash_score_abc(song.score, song.score.caption[:60], lyric_lines=opts["lyric_lines"], instrumental=not sung)
        flash_parts = [p for p in song.parts if any(s.name == p.name for s in plan.stems)]
        if not sung:
            # The mock plays the melody on an instrument, as Flash is asked to.
            flash_parts += [p for p in song.parts if p.track == "vocals" and p not in flash_parts]
        notes: list[str] = []
        if opts["instrumental"] and is_sung(song.score):
            notes.append("Instrumental: an instrument plays the melody and the lyrics were left out.")
        extra: dict[str, Any] = {}
        if opts["style_song"]:
            from .models.flash_api import StyleRef

            extra["style"] = StyleRef(opts["style_song"], opts["style_start"], opts["style_as"])
        flash = self._flash(opts["speed"])
        if getattr(flash, "ENGINE", "") == "service":
            chk = flash.check()
            if not chk.get("ok"):
                raise StepError(str(chk.get("detail") or "ACE Music Flash isn't reachable. Run `faw flash check`."))
        try:
            res = flash.render(abc=abc, caption=caption, lyrics=lyrics, grid=grid, seed=opts["seed"], parts=flash_parts, progress=progress, **extra)
        except Exception as e:  # noqa: BLE001
            raise StepError(f"Flash failed: {e}") from e
        finally:
            if opts["release"]:
                try:
                    flash.release()
                except Exception:  # noqa: BLE001
                    pass
        info = {k: v for k, v in res.info.items() if isinstance(v, (str, int, float, bool))}
        if extra.get("style") is not None:
            where = info.get("style_start")
            notes.append(f"Style taken from {Path(opts['style_song']).name}" + (f", from {where:g} s." if isinstance(where, (int, float)) else "."))
            if info.get("style_ignored"):
                notes.append("Test mode: the style was not followed.")
        return Outputs({"song": au.fit_length(res.audio, grid.length)}, notes, {"seed": res.seed, "instrumental": not sung, **info})

    def _separator(self, model_id: str, role: str, quality: str = "default") -> Any:
        """The separator for a model id, or a StepError that says what to set up."""
        if self._separator_factory is not None:
            return self._separator_factory(model_id, role)
        from .separate import AudioCppSeparator, MockSeparator

        if self.backend == "mock":
            return MockSeparator() if role == "vocals" else None
        if model_id.startswith("stem-fission"):
            from .stemfission import MODEL_FOR_ID, StemFissionSeparator

            model = MODEL_FOR_ID[model_id]
            stems = {"vocals": ("vocals",), "stems": ("drums", "bass", "other"), "dereverb": None}[role]
            sep = StemFissionSeparator.from_settings(self.s, model, quality="" if quality == "default" else quality, stems=stems)
            chk = sep.check()
            if not chk.get("ok"):
                raise StepError(f"{chk.get('error', 'Stem Fission is not set up')} See docs/getting-started-windows.md (Stem Fission).")
            return sep
        if model_id == "deformer":
            from .deformer import DeformerSeparator

            sep = DeformerSeparator.from_settings(self.s)
            chk = sep.check()
            if not chk.get("ok"):
                raise StepError(f"DeFormer isn't ready: {chk.get('error', 'not set up')}. See docs/getting-started-windows.md (DeFormer).")
            return sep
        cli = self.s.audiocpp_cli or "audiocpp_cli"
        if model_id == "mel-band-roformer":
            if not self.s.vocal_separator_model:
                raise StepError("No vocal separator model is set. Set FAW_VOCAL_SEPARATOR_MODEL to the Mel-Band RoFormer GGUF (docs/milestone-1c.md).")
            sep = AudioCppSeparator(cli, self.s.vocal_separator_model, "mel_band_roformer", backend=self.s.audiocpp_backend, extra_args=self.s.audiocpp_args, cpu_fallback=self.s.audiocpp_cpu_fallback)
        elif model_id == "htdemucs":
            if not self.s.stem_separator_model:
                raise StepError("No stem separator model is set. Set FAW_STEM_SEPARATOR_MODEL to the HTDemucs GGUF (docs/milestone-1c.md).")
            fam = self.s.stem_separator_family if self.s.stem_separator_family.startswith("htdemucs") else "htdemucs"
            sep = AudioCppSeparator(cli, self.s.stem_separator_model, fam, backend=self.s.audiocpp_backend, extra_args=self.s.audiocpp_args, cpu_fallback=self.s.audiocpp_cpu_fallback)
        else:
            raise StepError(f"No separator for {model_id}")
        chk = sep.check()
        if not chk.get("ok"):
            raise StepError(f"{sep.name} isn't ready: {chk.get('error', chk)}. Check FAW_AUDIOCPP_CLI (docs/milestone-1c.md).")
        return sep

    def _generate(self, req: GenRequest, model_id: str) -> Any:
        if self.backend == "real" and model_id == "acestep-1.5-turbo":
            req.extra.setdefault("model", self.s.acestep_turbo_model)
        try:
            return self.model.generate(req, None)
        except Exception as e:  # noqa: BLE001
            raise StepError(f"ACE-Step failed ({req.task}{' ' + req.track if req.track else ''}): {e}. Is ACE-Step's API server running? `faw status` shows it.") from e

    def _step_separate_vocal(self, inputs, opts, model_id, mode, progress) -> Outputs:
        from .separate import SeparatorError, vocal_split

        mix = inputs["mix"]
        song_len = len(mix)
        if model_id and model_id.startswith("acestep"):
            song: Song | None = inputs.get("midi")
            if song is None:
                raise StepError("ACE-Step's extract needs the song's tempo and key: connect the MIDI master to this step.")
            progress(0.1, "ACE-Step extract of the vocal")
            vstem = song.vocal_stem()
            caption = f"{vstem.prompt if vstem else 'lead vocal'}. {song.score.caption}"[:512]
            res = self._generate(GenRequest("extract", caption, song.grid, track="vocals", src_audio=au.fit_length(mix, song.grid.length)), model_id)
            vocal = au.fit_length(res.audio, song_len)
            return Outputs({"vocal": vocal, "instrumental": mix}, ["ACE-Step's extract makes a new vocal, so the instrumental is the whole mix."])
        sep = self._separator(model_id or "", "vocals", opts["quality"])
        progress(0.1, f"{sep.name}")
        try:
            vocal, inst = vocal_split(sep.separate(mix, SR), mix)
        except SeparatorError as e:
            raise StepError(str(e)) from e
        fell_back = [getattr(sep, "last_note", "")] if getattr(sep, "last_note", "") else []
        return Outputs({"vocal": au.fit_length(vocal, song_len), "instrumental": au.fit_length(inst, song_len)}, fell_back, {"separator": sep.name})

    def _step_carve_instruments(self, inputs, opts, model_id, mode, progress) -> Outputs:
        from .separate import SeparatorError, stems_for_track

        mix, song = inputs["mix"], inputs["midi"]
        grid = song.grid
        plan = song.score.to_plan(include_vocals=False)
        notes: list[str] = []
        cut: dict[str, np.ndarray] = {}
        if model_id in ("htdemucs", "deformer") or (model_id or "").startswith("stem-fission"):
            sep = self._separator(model_id, "stems", opts["quality"])
            if sep is None:
                notes.append(f"Test mode has no {model_id}; ACE-Step's extract stood in.")
            else:
                progress(0.05, sep.name)
                try:
                    cut = sep.separate(mix, SR)
                except SeparatorError as e:
                    raise StepError(str(e)) from e
                if getattr(sep, "last_note", ""):
                    notes.append(sep.last_note)
        stems: dict[str, np.ndarray] = {}
        n = len(plan.stems)
        for i, st in enumerate(plan.stems, 1):
            progress(0.1 + 0.9 * (i - 1) / max(1, n), st.name)
            keys = stems_for_track(cut, st.track) if cut else []
            if cut and not keys:
                notes.append(f"{st.name}: the separator has no stem for {st.track}, so it was left out.")
                continue
            if keys:
                x = au.mix([cut[k] for k in keys], grid.length) if len(keys) > 1 else cut[keys[0]]
            else:
                req = GenRequest("extract", f"{st.prompt}. {plan.caption}"[:512], grid, track=st.track, src_audio=mix, seed=opts["seed"] + i)
                x = self._generate(req, "acestep-1.5-base").audio
            stems[st.name] = au.fit_length(x, grid.length)
        return Outputs({"stems": stems}, notes)

    def _step_dereverb_vocal(self, inputs, opts, model_id, mode, progress) -> Outputs:
        from .separate import SeparatorError

        vocal = inputs["vocal"]
        n = len(vocal)
        if self.backend == "mock" and self._separator_factory is None:
            # Test mode: a fixed split stands in for the model.
            return Outputs({"vocal": (vocal * 0.85).astype(np.float32), "reverb": (vocal * 0.15).astype(np.float32)})
        sep = self._separator(model_id or "", "dereverb", opts["quality"])
        progress(0.1, sep.name)
        try:
            out = sep.separate(vocal, SR)
        except SeparatorError as e:
            raise StepError(str(e)) from e
        if "vocals" not in out:
            raise StepError(f"{sep.name} gave no dry vocal (got {', '.join(out) or 'nothing'})")
        dry = au.fit_length(out["vocals"], n)
        reverb = au.fit_length(out["reverb"], n) if "reverb" in out else (au.fit_length(vocal, n) - dry).astype(np.float32)
        return Outputs({"vocal": dry, "reverb": reverb}, [], {"separator": sep.name})

    def _step_cover_stems(self, inputs, opts, model_id, mode, progress) -> Outputs:
        src: dict[str, np.ndarray] = inputs["stems"]
        song: Song = inputs["midi"]
        grid = song.grid
        plan = song.score.to_plan(include_vocals=True)
        out: dict[str, np.ndarray] = {}
        notes: list[str] = []
        n = len(src)
        for i, (name, x) in enumerate(src.items(), 1):
            progress((i - 1) / max(1, n), f"{name} at {opts['strength']:.2f}")
            st = song.stem_info(name)
            track = st.track if st else "keyboard"
            prompt = st.prompt if st else name
            if not st:
                notes.append(f"{name} isn't a part of the MIDI master, so it was covered as keyboard.")
            req = GenRequest("cover", f"{prompt}. {plan.caption}"[:512], grid, track=track, src_audio=x, seed=opts["seed"] + i, cover_strength=opts["strength"])
            out[name] = au.fit_length(self._generate(req, model_id or "acestep-1.5-base").audio, grid.length)
        return Outputs({"stems": out}, notes, {"strength": opts["strength"]})

    def _step_timing_cleanup(self, inputs, opts, model_id, mode, progress) -> Outputs:
        song: Song = inputs["midi"]
        grid = song.grid
        spb = grid.seconds_per_bar
        segments = [(s.start_bar * spb, (s.start_bar + s.bars) * spb) for s in song.score.sections]
        by_name = {p.name: p for p in song.parts}
        report: dict[str, Any] = {}
        notes: list[str] = []

        def clean(x: np.ndarray, notes_s: list[tuple[float, float, int]], vocal: bool) -> tuple[np.ndarray, dict[str, Any]]:
            times = [s for s, _, _ in notes_s]
            rep: dict[str, Any] = {"leak_db_before": cleanup.gap_leak_db(x, SR, notes_s), "timing_before": cleanup.onset_offsets_ms(x, SR, times).get("median_ms")}
            y = x
            if opts["lock"] and times:
                y, lock = cleanup.timing_lock(y, SR, times, segments, max_shift=opts["max_shift_ms"] / 1000)
                rep["shift_ms"] = lock.get("lag_ms")
            if opts["gate"] and notes_s:
                y = cleanup.midi_gate(y, SR, notes_s, join_gap=0.6 if vocal else 0.3, release=0.25 if vocal else 0.15)
            rep["leak_db_after"] = cleanup.gap_leak_db(y, SR, notes_s)
            rep["timing_after"] = cleanup.onset_offsets_ms(y, SR, times).get("median_ms")
            return y.astype(np.float32), rep

        values: dict[str, Any] = {}
        stems = inputs.get("stems")
        if stems is not None:
            out = {}
            for i, (name, x) in enumerate(stems.items(), 1):
                progress((i - 1) / max(1, len(stems) + 1), name)
                part = by_name.get(name)
                if part is None:
                    notes.append(f"{name} has no part in the MIDI master, so it was left as it was.")
                    out[name] = x
                    continue
                out[name], report[name] = clean(au.fit_length(x, grid.length), _part_seconds(part, grid), False)
            values["stems"] = out
        else:
            values["stems"] = {}
        vocal = inputs.get("vocal")
        if vocal is not None:
            progress(0.9, "vocal")
            melody = _melody_seconds(song.score, grid)
            if melody:
                values["vocal"], report["vocal"] = clean(au.fit_length(vocal, grid.length), melody, True)
            else:
                values["vocal"] = vocal
                notes.append("The MIDI master has no melody, so the vocal was left as it was.")
        else:
            values["vocal"] = au.silence(grid.length)
        return Outputs(values, notes, {"report": report})

    def _step_mix(self, inputs, opts, model_id, mode, progress) -> Outputs:
        audios = list((inputs.get("stems") or {}).values())
        gains = [1.0] * len(audios)
        vocal = inputs.get("vocal")
        if vocal is not None:
            audios.append(vocal)
            gains.append(float(10 ** (opts["vocal_db"] / 20)))
        n = max((len(a) for a in audios), default=SR)
        return Outputs({"mix": au.mix(audios, n, gains)}, [], {"stems": len(audios)})
