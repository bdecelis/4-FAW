"""Flows: the song pipeline as a graph of steps you can rewire.

A flow is a list of nodes (steps) and edges (wires). Each step has typed inputs and
outputs, so only matching ports connect:

- ``lyrics``: lyric text with [Verse] / [Chorus] tags
- ``midi``: the MIDI master (every part, the melody with its lyrics, the sections)
- ``mix``: one piece of audio the length of the song (a full mix or an instrumental)
- ``stem``: one stem (the vocal)
- ``stems``: a set of named stems (drums, bass, guitars and so on)

Each step can say which model runs it (a dropdown filled from the model registry) and
has its own options (seed, cover strength, Flash speed setting and so on). A flow is
saved as a JSON recipe file in the project's ``flows`` folder. ``flow_runner`` works
through a flow and keeps every step's result, so changing one step reruns only that
step and the ones after it.

This module has no audio code: the catalogue, the file format, checks, presets and the
cache keys that decide what reruns.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .registry import Registry

FLOW_VERSION = 1

PORT_TYPES: dict[str, dict[str, str]] = {
    "lyrics": {"label": "Lyrics", "color": "#c792ea", "help": "Lyric text with [Verse] / [Chorus] tags"},
    "midi": {"label": "MIDI master", "color": "#f2c94c", "help": "Every part, the melody with its lyrics and the sections, on one tempo grid"},
    "mix": {"label": "Mix", "color": "#4f8cff", "help": "One piece of audio the length of the song: a full mix or an instrumental"},
    "stem": {"label": "Stem", "color": "#6fcf97", "help": "One stem, such as the vocal"},
    "stems": {"label": "Stems", "color": "#2fb8a6", "help": "A set of named stems, one per part"},
}


# -- the step catalogue -------------------------------------------------------------------


@dataclass(frozen=True)
class Port:
    name: str
    type: str
    label: str
    optional: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type, "label": self.label, "optional": self.optional}


@dataclass(frozen=True)
class Option:
    name: str
    label: str
    kind: str  # int, float, bool, text, longtext, choice, path
    default: Any = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()
    help: str = ""
    advanced: bool = False  # shown only in the side panel, not on the node
    nullable: bool = False  # empty means "let the step decide"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "label": self.label, "kind": self.kind, "default": self.default, "help": self.help, "advanced": self.advanced, "nullable": self.nullable}
        for k in ("min", "max", "step"):
            if getattr(self, k) is not None:
                d[k] = getattr(self, k)
        if self.choices:
            d["choices"] = list(self.choices)
        return d

    def coerce(self, value: Any) -> Any:
        """The option's value in its proper type. Raises ValueError for a bad value."""
        if value is None or (value == "" and self.kind not in ("text", "longtext", "path")):
            if self.nullable:
                return None
            if value is None:
                return self.default
            raise ValueError(f"{self.label} needs a value")
        if self.kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if self.kind in ("int", "float"):
            try:
                v: float = int(value) if self.kind == "int" else float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{self.label} must be a number, not {value!r}") from None
            if self.min is not None and v < self.min:
                raise ValueError(f"{self.label} must be at least {self.min:g}")
            if self.max is not None and v > self.max:
                raise ValueError(f"{self.label} must be at most {self.max:g}")
            return v
        if self.kind == "choice":
            if value not in self.choices:
                raise ValueError(f"{self.label} must be one of {', '.join(self.choices)}, not {value!r}")
            return value
        return str(value)


@dataclass(frozen=True)
class StepType:
    type: str
    label: str
    group: str
    description: str
    inputs: tuple[Port, ...] = ()
    outputs: tuple[Port, ...] = ()
    options: tuple[Option, ...] = ()
    models: tuple[str, ...] = ()  # registry ids this step can run with; empty: no model
    default_model: str | None = None
    task: str = ""  # the registry task the model must be able to do
    version: int = 1  # bump when the step's code changes what it makes, so old results rerun

    def input(self, name: str) -> Port | None:
        return next((p for p in self.inputs if p.name == name), None)

    def output(self, name: str) -> Port | None:
        return next((p for p in self.outputs if p.name == name), None)

    def option(self, name: str) -> Option | None:
        return next((o for o in self.options if o.name == name), None)


SEP_QUALITY = Option(
    "quality", "Separation quality", "choice", "default", choices=("default", "medium", "high", "highest"), advanced=True,
    help="Stem Fission only: higher is slower and cleaner. Default is highest for v1-Large and medium for v1-Small",
)
SEED = Option("seed", "Seed", "int", 1234, min=0, max=2**31 - 1, help="The same seed with the same settings gives the same result")

STEPS: tuple[StepType, ...] = (
    StepType(
        "lyrics",
        "Lyrics",
        "Write",
        "The words to sing, with [Verse] and [Chorus] tags. The song's form follows them.",
        outputs=(Port("lyrics", "lyrics", "Lyrics"),),
        options=(Option("text", "Lyrics", "longtext", "", help="One line per sung phrase; tags such as [Verse] start a section"),),
    ),
    StepType(
        "write_song",
        "Write the song (MIDI master)",
        "Write",
        "Writes the chords, every part and a melody that sings the lyrics, into one MIDI file.",
        inputs=(Port("lyrics", "lyrics", "Lyrics", optional=True),),
        outputs=(Port("midi", "midi", "MIDI master"),),
        options=(
            Option("description", "Description", "longtext", "110 bpm nu-metal with heavy drums, distorted bass, palm-muted guitars, atmospheric synth pads and a male vocal", help="Style, instruments and mood"),
            Option("bpm", "Tempo (BPM)", "float", None, min=30, max=300, nullable=True, help="Empty lets the language model choose"),
            Option("key", "Key", "text", "", help="For example C minor. Empty lets the language model choose"),
            SEED,
            Option("bars", "Bars without lyrics", "int", 16, min=4, max=256, advanced=True, help="Song length when no lyrics are connected"),
            Option("bars_per_line", "Bars per lyric line", "int", 2, min=1, max=8, advanced=True),
            Option("intro_bars", "Intro bars", "int", 4, min=0, max=32, advanced=True),
            Option("outro_bars", "Outro bars", "int", 4, min=0, max=32, advanced=True),
            Option("midi_file", "Use this MIDI file", "path", "", advanced=True, help="A MIDI master from an earlier run, edited in a DAW. Replaces the writing step"),
        ),
        models=("gpt-oss-20b", "devstral-24b", "rule-planner"),
        default_model="gpt-oss-20b",
        task="plan",
    ),
    StepType(
        "render_guides",
        "Render guides",
        "Render",
        "Plays every instrument part of the MIDI master through a SoundFont (or the built-in synth), one stem per part.",
        inputs=(Port("midi", "midi", "MIDI master"),),
        outputs=(Port("guides", "stems", "Guide stems"),),
        options=(SEED, Option("include_vocal", "Include a vocal guide", "bool", False, advanced=True, help="Also render the melody as an instrument")),
        models=("fluidsynth",),
        default_model="fluidsynth",
        task="render_midi",
    ),
    StepType(
        "flash_song",
        "Flash song",
        "Render",
        "ACE Music Flash sings the lyrics and plays the whole song from the MIDI master's score.",
        inputs=(Port("midi", "midi", "MIDI master"),),
        outputs=(Port("song", "mix", "Full song"),),
        options=(
            SEED,
            Option("speed", "Speed setting", "choice", "auto", choices=("auto", "transformers", "nanovllm", "vllm"), help="Flash's language-model runtime; auto picks the fastest one installed"),
            Option("lyric_lines", "Lyrics in the score", "bool", False, advanced=True, help="Also write the lyrics into the score as ABC w: lines"),
            Option("release", "Free the GPU afterwards", "bool", True, advanced=True, help="Stop Flash after its render so the next model has the memory"),
            Option("reuse_wav", "Reuse this Flash song", "path", "", advanced=True, help="A Flash render from an earlier run (00-flash-full-mix.wav), used instead of a new render"),
        ),
        models=("ace-music-v1-flash",),
        default_model="ace-music-v1-flash",
        task="score_render",
    ),
    StepType(
        "groova_song",
        "GroovaMusic song",
        "Render",
        "GroovaMusic Producer sings and plays a whole song from a style prompt and the lyrics, as one mix. It takes no MIDI master, so its song won't follow 4-FAW's score; with score planning on it writes its own. Academic research licence: experimental projects only.",
        inputs=(Port("lyrics", "lyrics", "Lyrics"),),
        outputs=(Port("song", "mix", "Full song"),),
        options=(
            Option("style", "Style prompt", "longtext", "A heavy nu-metal track at 110 bpm with driving drums, distorted bass, palm-muted guitars, atmospheric synth pads and a male vocal", help="Genre, instruments, mood and voice, in plain words"),
            SEED,
            Option("max_seconds", "Longest length (s)", "float", 240.0, min=10, max=400, step=10, help="GroovaMusic decides where the song ends; this is the most it may run"),
            Option("cot", "Score planning", "bool", False, help="GroovaMusic writes its own ABC score first and follows it (its --cot setting). Slower"),
            Option("steps", "Sampling steps", "int", 40, min=4, max=200, advanced=True, help="Steps per audio patch in its flow head (its default is 40)"),
            Option("cfg", "Prompt strength (CFG)", "float", 1.5, min=1.0, max=5.0, step=0.1, advanced=True, help="How closely it follows the style prompt and lyrics (its default is 1.5)"),
            Option("reuse_wav", "Reuse this GroovaMusic song", "path", "", advanced=True, help="A GroovaMusic render from an earlier run, used instead of a new one"),
        ),
        models=("groovamusic-producer",),
        default_model="groovamusic-producer",
        task="text2music",
    ),
    StepType(
        "separate_vocal",
        "Separate the vocal",
        "Separate",
        "Splits the vocal out of a mix, leaving the instrumental. ACE-Step's extract also needs the MIDI master.",
        inputs=(Port("mix", "mix", "Mix"), Port("midi", "midi", "MIDI master", optional=True)),
        outputs=(Port("vocal", "stem", "Vocal"), Port("instrumental", "mix", "Instrumental")),
        options=(SEP_QUALITY,),
        models=("mel-band-roformer", "stem-fission-v1-large", "stem-fission-v1-small", "deformer", "acestep-1.5-base"),
        default_model="mel-band-roformer",
        task="",  # separate, or extract for ACE-Step
    ),
    StepType(
        "carve_instruments",
        "Carve out instruments",
        "Separate",
        "Cuts one stem per instrument part out of an instrumental: with a separator, or with ACE-Step's extract. Stem Fission and HTDemucs give drums, bass and other, so parts without a stem of their own share other until the timing clean-up gates them.",
        inputs=(Port("mix", "mix", "Instrumental"), Port("midi", "midi", "MIDI master")),
        outputs=(Port("stems", "stems", "Stems"),),
        options=(SEED, SEP_QUALITY),
        models=("acestep-1.5-base", "stem-fission-v1-large", "stem-fission-v1-small", "htdemucs", "deformer"),
        default_model="acestep-1.5-base",
        task="",
    ),
    StepType(
        "cover_stems",
        "ACE-Step cover per stem",
        "Restyle",
        "Restyles each stem with ACE-Step's cover task: low strength keeps the stem's sound, high strength keeps only its notes.",
        inputs=(Port("stems", "stems", "Stems"), Port("midi", "midi", "MIDI master")),
        outputs=(Port("stems", "stems", "Covered stems"),),
        options=(
            Option("strength", "Cover strength", "float", 0.7, min=0.0, max=1.0, step=0.05, help="How much of the source stem is kept (ACE-Step's audio_cover_strength)"),
            SEED,
        ),
        models=("acestep-1.5-base", "acestep-1.5-turbo"),
        default_model="acestep-1.5-base",
        task="cover",
    ),
    StepType(
        "dereverb_vocal",
        "Remove the vocal's reverb",
        "Clean up",
        "Takes the reverb off an isolated vocal, giving a dry vocal and the reverb on its own (Stem Fission de-reverb).",
        inputs=(Port("vocal", "stem", "Vocal"),),
        outputs=(Port("vocal", "stem", "Dry vocal"), Port("reverb", "stem", "Reverb")),
        options=(SEP_QUALITY,),
        models=("stem-fission-dereverb",),
        default_model="stem-fission-dereverb",
        task="dereverb",
    ),
    StepType(
        "timing_cleanup",
        "Timing clean-up",
        "Clean up",
        "Moves each stem onto its part's note starts (timing lock) and turns it down where its part is silent (gate).",
        inputs=(Port("midi", "midi", "MIDI master"), Port("stems", "stems", "Stems", optional=True), Port("vocal", "stem", "Vocal", optional=True)),
        outputs=(Port("stems", "stems", "Clean stems"), Port("vocal", "stem", "Clean vocal")),
        options=(
            Option("lock", "Timing lock", "bool", True),
            Option("gate", "Gate silent parts", "bool", True),
            Option("max_shift_ms", "Largest move (ms)", "float", 80.0, min=0, max=500, step=5, advanced=True),
        ),
    ),
    StepType(
        "mix",
        "Mix",
        "Mix",
        "Adds the stems and the vocal into one song.",
        inputs=(Port("stems", "stems", "Stems", optional=True), Port("vocal", "stem", "Vocal", optional=True)),
        outputs=(Port("mix", "mix", "Song"),),
        options=(Option("vocal_db", "Vocal level (dB)", "float", 0.0, min=-24, max=12, step=0.5),),
    ),
)

CATALOG: dict[str, StepType] = {s.type: s for s in STEPS}


def model_tasks(step: StepType, model_id: str) -> str:
    """The registry task a model does in a step (ACE-Step extracts where others separate)."""
    if step.task:
        return step.task
    return "extract" if model_id.startswith("acestep") else "separate"


def catalog_json(registry: Registry) -> dict[str, Any]:
    """The catalogue for the UI: ports, steps and, for each step, its models with their
    licence tier and the modes that allow them."""
    steps = []
    for s in STEPS:
        models = []
        for mid in s.models:
            try:
                e = registry.get(mid)
            except KeyError:
                continue
            models.append(
                {
                    "id": e.id,
                    "name": e.name,
                    "tier": e.tier,
                    "licence": e.licence,
                    "conditions": list(e.conditions),
                    "notes": e.notes,
                    "allowed": {m: registry.allowed(e, m) for m in ("commercial", "experimental")},
                }
            )
        steps.append(
            {
                "type": s.type,
                "label": s.label,
                "group": s.group,
                "description": s.description,
                "inputs": [p.to_dict() for p in s.inputs],
                "outputs": [p.to_dict() for p in s.outputs],
                "options": [o.to_dict() for o in s.options],
                "models": models,
                "default_model": s.default_model,
            }
        )
    return {"version": FLOW_VERSION, "port_types": PORT_TYPES, "steps": steps}


# -- the file format ----------------------------------------------------------------------


class FlowNode(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    type: str
    model: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    position: dict[str, float] = Field(default_factory=lambda: {"x": 0.0, "y": 0.0})
    label: str = ""


class FlowEdge(BaseModel):
    id: str = ""
    source: str
    source_port: str
    target: str
    target_port: str


class Flow(BaseModel):
    version: int = FLOW_VERSION
    name: str = Field(default="Untitled flow", max_length=80)
    description: str = ""
    nodes: list[FlowNode] = Field(default_factory=list)
    edges: list[FlowEdge] = Field(default_factory=list)

    def node(self, node_id: str) -> FlowNode:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def inputs_of(self, node_id: str) -> dict[str, FlowEdge]:
        return {e.target_port: e for e in self.edges if e.target == node_id}


@dataclass
class Problem:
    message: str
    node: str | None = None
    edge: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"message": self.message, "node": self.node, "edge": self.edge}


class FlowError(ValueError):
    def __init__(self, problems: list[Problem]):
        self.problems = problems
        super().__init__("; ".join(p.message for p in problems))


def node_options(node: FlowNode) -> dict[str, Any]:
    """The node's options with defaults filled in and types fixed (unknown names dropped).
    Raises ValueError for a bad value."""
    step = CATALOG[node.type]
    out: dict[str, Any] = {}
    for o in step.options:
        out[o.name] = o.coerce(node.options.get(o.name, o.default))
    return out


def node_model(node: FlowNode) -> str | None:
    step = CATALOG[node.type]
    return node.model or step.default_model if step.models else None


def topo_order(flow: Flow) -> list[str]:
    """Node ids in run order. Raises FlowError on a loop."""
    ids = [n.id for n in flow.nodes]
    deps: dict[str, set[str]] = {i: set() for i in ids}
    for e in flow.edges:
        if e.target in deps and e.source in deps:
            deps[e.target].add(e.source)
    order: list[str] = []
    done: set[str] = set()
    # Keep the flow's own node order among nodes that are ready together, so runs are stable.
    while len(order) < len(ids):
        ready = [i for i in ids if i not in done and deps[i] <= done]
        if not ready:
            stuck = [i for i in ids if i not in done]
            raise FlowError([Problem(f"The wires make a loop through {', '.join(stuck)}", node=stuck[0])])
        for i in ready:
            order.append(i)
            done.add(i)
    return order


def check_flow(flow: Flow, registry: Registry, mode: str) -> list[Problem]:
    """Everything that would stop the flow from running, in the order a person would fix it."""
    problems: list[Problem] = []
    seen: set[str] = set()
    for n in flow.nodes:
        if n.id in seen:
            problems.append(Problem(f"Two steps have the id {n.id!r}", node=n.id))
        seen.add(n.id)
        step = CATALOG.get(n.type)
        if step is None:
            problems.append(Problem(f"Unknown step type {n.type!r}", node=n.id))
            continue
        try:
            node_options(n)
        except ValueError as e:
            problems.append(Problem(f"{step.label}: {e}", node=n.id))
        if step.models:
            mid = node_model(n)
            if mid not in step.models:
                problems.append(Problem(f"{step.label} can't run with {mid!r}; pick one of {', '.join(step.models)}", node=n.id))
            else:
                e = registry.get(mid)
                if not registry.allowed(e, mode):
                    tier = e.tier.replace("_", "-")
                    problems.append(Problem(f"{step.label}: {e.name} is {tier} ({e.licence}), so only experimental projects can use it", node=n.id))
    nodes = {n.id: n for n in flow.nodes}
    filled: dict[tuple[str, str], str] = {}
    for e in flow.edges:
        eid = e.id or f"{e.source}.{e.source_port}->{e.target}.{e.target_port}"
        src, dst = nodes.get(e.source), nodes.get(e.target)
        if src is None or dst is None or src.type not in CATALOG or dst.type not in CATALOG:
            problems.append(Problem(f"A wire goes to a step that isn't there ({eid})", edge=eid))
            continue
        out, inp = CATALOG[src.type].output(e.source_port), CATALOG[dst.type].input(e.target_port)
        if out is None or inp is None:
            problems.append(Problem(f"A wire uses a port that isn't there ({eid})", edge=eid, node=dst.id))
            continue
        if out.type != inp.type:
            problems.append(Problem(f"{CATALOG[dst.type].label}: {inp.label} takes {PORT_TYPES[inp.type]['label']}, not {PORT_TYPES[out.type]['label']}", edge=eid, node=dst.id))
        if (e.target, e.target_port) in filled:
            problems.append(Problem(f"{CATALOG[dst.type].label}: {inp.label} has two wires; keep one", edge=eid, node=dst.id))
        filled[(e.target, e.target_port)] = eid
    for n in flow.nodes:
        step = CATALOG.get(n.type)
        if step is None:
            continue
        for p in step.inputs:
            if not p.optional and (n.id, p.name) not in filled:
                problems.append(Problem(f"{step.label}: connect its {p.label} input", node=n.id))
        if n.type in ("timing_cleanup", "mix") and not any((n.id, p.name) in filled for p in step.inputs if p.optional):
            problems.append(Problem(f"{step.label}: connect stems, a vocal or both", node=n.id))
    try:
        topo_order(flow)
    except FlowError as e:
        problems.extend(e.problems)
    return problems


# -- cache keys -----------------------------------------------------------------------------


def _file_stamp(path: str) -> dict[str, Any]:
    p = Path(path)
    try:
        st = p.stat()
        return {"path": str(p.resolve()), "size": st.st_size, "mtime": int(st.st_mtime)}
    except OSError:
        return {"path": path, "missing": True}


def node_keys(flow: Flow, *, backend: str = "real") -> dict[str, str]:
    """A key per node from its type, model, options and the keys of what feeds it. A step
    whose key is unchanged has the same result, so only changed steps and the ones after
    them rerun. Files named in options count by size and date."""
    keys: dict[str, str] = {}
    for nid in topo_order(flow):
        n = flow.node(nid)
        step = CATALOG[n.type]
        opts = node_options(n)
        for o in step.options:
            if o.kind == "path" and opts.get(o.name):
                opts[o.name] = _file_stamp(opts[o.name])
        ins = {port: [keys.get(e.source, "?"), e.source_port] for port, e in sorted(flow.inputs_of(nid).items())}
        blob = {"type": n.type, "v": step.version, "model": node_model(n), "options": opts, "inputs": ins, "backend": backend}
        keys[nid] = hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]
    return keys


# -- presets ----------------------------------------------------------------------------------


def _e(src: str, sp: str, dst: str, dp: str) -> dict[str, str]:
    return {"id": f"{src}.{sp}-{dst}.{dp}", "source": src, "source_port": sp, "target": dst, "target_port": dp}


def _n(nid: str, typ: str, x: float, y: float, **kw: Any) -> dict[str, Any]:
    return {"id": nid, "type": typ, "position": {"x": x, "y": y}, **kw}


def _default_lyrics() -> str:
    from .experiments_m1c import DEFAULT_LYRICS

    return DEFAULT_LYRICS


def presets() -> list[dict[str, Any]]:
    """Milestone 1c's two methods as flows, with the same defaults as `faw m1c`, and flows built on them
    (Stem Fission; GroovaMusic, which only experimental projects can run)."""
    lyr = _default_lyrics()
    flash_song = Flow.model_validate(
        {
            "name": "Flash song, carved",
            "description": "Milestone 1c method 1: Flash sings and plays the whole song from the MIDI master; the vocal is separated and the instruments are carved out of the rest, then cleaned up on the MIDI grid.",
            "nodes": [
                _n("lyrics", "lyrics", 0, 120, options={"text": lyr}),
                _n("song", "write_song", 300, 120),
                _n("flash", "flash_song", 620, 40),
                _n("vocal", "separate_vocal", 920, 40),
                _n("carve", "carve_instruments", 1220, 180),
                _n("clean", "timing_cleanup", 1520, 100),
                _n("mix", "mix", 1820, 100),
            ],
            "edges": [
                _e("lyrics", "lyrics", "song", "lyrics"),
                _e("song", "midi", "flash", "midi"),
                _e("flash", "song", "vocal", "mix"),
                _e("song", "midi", "vocal", "midi"),
                _e("vocal", "instrumental", "carve", "mix"),
                _e("song", "midi", "carve", "midi"),
                _e("song", "midi", "clean", "midi"),
                _e("carve", "stems", "clean", "stems"),
                _e("vocal", "vocal", "clean", "vocal"),
                _e("clean", "stems", "mix", "stems"),
                _e("clean", "vocal", "mix", "vocal"),
            ],
        }
    )
    guide_cover = Flow.model_validate(
        {
            "name": "MIDI guides + cover",
            "description": "Milestone 1c method 2: every instrument part is played from the MIDI master and restyled by ACE-Step's cover task, then mixed with Flash's separated vocal.",
            "nodes": [
                _n("lyrics", "lyrics", 0, 160, options={"text": lyr}),
                _n("song", "write_song", 300, 160),
                _n("guides", "render_guides", 620, 280),
                _n("cover", "cover_stems", 920, 280, options={"strength": 0.7}),
                _n("flash", "flash_song", 620, 20),
                _n("vocal", "separate_vocal", 920, 20),
                _n("clean", "timing_cleanup", 1220, 160),
                _n("mix", "mix", 1520, 160),
            ],
            "edges": [
                _e("lyrics", "lyrics", "song", "lyrics"),
                _e("song", "midi", "guides", "midi"),
                _e("guides", "guides", "cover", "stems"),
                _e("song", "midi", "cover", "midi"),
                _e("song", "midi", "flash", "midi"),
                _e("flash", "song", "vocal", "mix"),
                _e("song", "midi", "vocal", "midi"),
                _e("song", "midi", "clean", "midi"),
                _e("cover", "stems", "clean", "stems"),
                _e("vocal", "vocal", "clean", "vocal"),
                _e("clean", "stems", "mix", "stems"),
                _e("clean", "vocal", "mix", "vocal"),
            ],
        }
    )
    stem_fission = flash_song.model_copy(deep=True)
    stem_fission.name = "Flash song, Stem Fission"
    stem_fission.description = "Like Flash song, carved, with Stem Fission v1-Large separating the vocal and carving the drums, bass and other out of the instrumental instead of ACE-Step's extract."
    stem_fission.node("vocal").model = "stem-fission-v1-large"
    stem_fission.node("carve").model = "stem-fission-v1-large"
    groova = Flow.model_validate(
        {
            "name": "GroovaMusic song, Stem Fission",
            "description": "Experimental (GroovaMusic's academic research licence): GroovaMusic sings and plays the whole song from a style prompt and the lyrics, and Stem Fission splits it into the vocal and the instrumental, with the vocal's reverb taken off. There is no MIDI master, so no carving or timing clean-up.",
            "nodes": [
                _n("lyrics", "lyrics", 0, 120, options={"text": lyr}),
                _n("groova", "groova_song", 300, 120),
                _n("vocal", "separate_vocal", 620, 120, model="stem-fission-v1-large"),
                _n("dry", "dereverb_vocal", 920, 40),
                _n("mix", "mix", 1220, 120),
            ],
            "edges": [
                _e("lyrics", "lyrics", "groova", "lyrics"),
                _e("groova", "song", "vocal", "mix"),
                _e("vocal", "vocal", "dry", "vocal"),
                _e("dry", "vocal", "mix", "vocal"),
            ],
        }
    )
    return [
        {"id": "m1c-flash-song", "name": flash_song.name, "description": flash_song.description, "flow": flash_song.model_dump()},
        {"id": "m1c-guide-cover", "name": guide_cover.name, "description": guide_cover.description, "flow": guide_cover.model_dump()},
        {"id": "stem-fission", "name": stem_fission.name, "description": stem_fission.description, "flow": stem_fission.model_dump()},
        {"id": "groova-stem-fission", "name": groova.name, "description": groova.description, "flow": groova.model_dump(), "experimental": True},
    ]


def preset(preset_id: str) -> Flow:
    for p in presets():
        if p["id"] == preset_id:
            return Flow.model_validate(p["flow"])
    raise KeyError(f"No preset {preset_id!r}; use one of {', '.join(p['id'] for p in presets())}")


# -- saving in a project ---------------------------------------------------------------------

_SAFE = re.compile(r"[^a-z0-9]+")


def flow_slug(name: str) -> str:
    s = _SAFE.sub("-", name.lower()).strip("-")[:60]
    return s or "flow"


@dataclass
class FlowFiles:
    """The recipe files of one project: <project>/flows/<slug>.json."""

    project_folder: Path
    folder: Path = field(init=False)

    def __post_init__(self) -> None:
        self.folder = Path(self.project_folder) / "flows"

    def path(self, name: str) -> Path:
        return self.folder / f"{flow_slug(name)}.json"

    def list(self) -> list[dict[str, Any]]:
        out = []
        for f in sorted(self.folder.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            out.append({"slug": f.stem, "name": data.get("name", f.stem), "description": data.get("description", ""), "updated_at": f.stat().st_mtime, "steps": len(data.get("nodes", []))})
        return out

    def save(self, flow: Flow) -> str:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.path(flow.name)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(flow.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)
        return path.stem

    def load(self, slug: str) -> Flow:
        path = self.folder / f"{flow_slug(slug)}.json"
        if not path.is_file():
            raise KeyError(slug)
        return Flow.model_validate_json(path.read_text(encoding="utf-8"))

    def delete(self, slug: str) -> bool:
        path = self.folder / f"{flow_slug(slug)}.json"
        if path.is_file():
            path.unlink()
            return True
        return False
