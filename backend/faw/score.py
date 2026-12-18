"""Song scores: the score-first plan for Milestone 1b.

A song score is a lead sheet: key, tempo, metre, sections, one chord symbol per bar,
a melody and lyrics. It is the source of truth that every stem is built from, so all
stems share one key, one tempo and one structure.

The language model writes the score as JSON (chords per bar and the melody as short
note strings per bar), because JSON is easy to check and repair. FAW then writes the
ABC notation itself. A theory check rejects scores with notes or chords outside the
key, bars that don't add up, or sections that don't cover the song, and asks the model
for a repair. If the model still fails, or none is running, a rule-based score is used.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from .planner import ORDER, ArrangementPlan, PlannedStem, Planner, Section, _extract_json, _sections_for
from .models.base import ACE_TRACKS

# -- pitch and key helpers -------------------------------------------------------------

LETTERS = "CDEFGAB"
NATURAL_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
# Keys written with flats (tonic letter + alteration).
FLAT_MAJOR = {"F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb"}
FLAT_MINOR = {"D", "G", "C", "F", "Bb", "Eb", "Ab"}

CHORD_QUALITIES: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "5": (0, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7": (0, 4, 7, 10),
    "m7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "add9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14),
}
_QUALITY_ALIASES = {"min": "m", "maj": "", "M": "", "-": "m", "M7": "maj7", "min7": "m7"}


class Key:
    """A key such as 'C minor' or 'Bb major', with its scale and how to spell notes in it."""

    def __init__(self, text: str):
        t = text.strip().replace("♯", "#").replace("♭", "b")
        m = re.match(r"^([A-Ga-g])\s*([#b]?)\s*(.*)$", t)
        if not m:
            raise ValueError(f"Can't read the key {text!r}; use a form like 'C minor' or 'Bb major'")
        self.letter = m.group(1).upper()
        self.alter = {"#": 1, "b": -1, "": 0}[m.group(2)]
        rest = m.group(3).lower()
        self.minor = rest.startswith("m") and not rest.startswith("maj")
        self.root = (NATURAL_PC[self.letter] + self.alter) % 12
        self.scale = tuple((self.root + i) % 12 for i in (MINOR if self.minor else MAJOR))
        tonic = self.letter + {1: "#", -1: "b", 0: ""}[self.alter]
        self.prefer_flats = tonic in (FLAT_MINOR if self.minor else FLAT_MAJOR)
        # Key signature: the alteration of each letter in this key's scale.
        i0 = LETTERS.index(self.letter)
        self.signature: dict[str, int] = {}
        for i, pc in enumerate(self.scale):
            letter = LETTERS[(i0 + i) % 7]
            alt = (pc - NATURAL_PC[letter] + 6) % 12 - 6
            self.signature[letter] = alt

    @property
    def name(self) -> str:
        return f"{self.letter}{ {1: '#', -1: 'b', 0: ''}[self.alter]} {'minor' if self.minor else 'major'}"

    @property
    def abc(self) -> str:
        return f"{self.letter}{ {1: '#', -1: 'b', 0: ''}[self.alter]}{'m' if self.minor else ''}"

    def pc_name(self, pc: int) -> str:
        """Name a pitch class the way this key would, e.g. 8 -> 'Ab' in C minor."""
        for letter, alt in self.signature.items():
            if (NATURAL_PC[letter] + alt) % 12 == pc % 12:
                return letter + {1: "#", -1: "b", 0: ""}[alt]
        names_flat = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
        names_sharp = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        return (names_flat if self.prefer_flats else names_sharp)[pc % 12]

    def spell(self, midi: int) -> tuple[str, int, int]:
        """(letter, alteration, octave) for a MIDI note; middle C is ('C', 0, 4)."""
        pc = midi % 12
        for letter, alt in self.signature.items():
            if (NATURAL_PC[letter] + alt) % 12 == pc:
                break
        else:
            options = [(lt, (pc - NATURAL_PC[lt] + 6) % 12 - 6) for lt in LETTERS]
            options = [(lt, a) for lt, a in options if abs(a) <= 1]
            want = -1 if self.prefer_flats else 1
            options.sort(key=lambda o: (o[1] != want and o[1] != 0, o[1] != 0))
            letter, alt = options[0]
        octave = (midi - alt - NATURAL_PC[letter]) // 12 - 1
        return letter, alt, octave

    def relative(self) -> "Key":
        if self.minor:
            return Key(f"{self.pc_name((self.root + 3) % 12)} major")
        return Key(f"{self.pc_name((self.root + 9) % 12)} minor")


def parse_chord(symbol: str) -> tuple[int, tuple[int, ...]]:
    """'Ab5' -> (8, (0, 7)); 'Cm' -> (0, (0, 3, 7)). Raises ValueError if unreadable."""
    s = symbol.strip().replace("♯", "#").replace("♭", "b")
    m = re.match(r"^([A-G])([#b]?)(.*)$", s)
    if not m:
        raise ValueError(f"Can't read the chord {symbol!r}")
    root = (NATURAL_PC[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]) % 12
    q = m.group(3).split("/")[0]
    q = _QUALITY_ALIASES.get(q, q)
    if q not in CHORD_QUALITIES:
        raise ValueError(f"Unknown chord quality in {symbol!r}; use one of {sorted(k or 'major' for k in CHORD_QUALITIES)}")
    return root, CHORD_QUALITIES[q]


def chord_pcs(symbol: str) -> set[int]:
    root, iv = parse_chord(symbol)
    return {(root + i) % 12 for i in iv}


NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")


def note_to_midi(text: str) -> int:
    m = NOTE_RE.match(text.strip())
    if not m:
        raise ValueError(f"Can't read the note {text!r}; use a form like 'Eb4'")
    return (int(m.group(3)) + 1) * 12 + NATURAL_PC[m.group(1).upper()] + {"#": 1, "b": -1, "": 0}[m.group(2)]


def midi_to_name(midi: int, key: Key) -> str:
    letter, alt, octave = key.spell(midi)
    return f"{letter}{ {1: '#', -1: 'b', 0: ''}[alt]}{octave}"


# -- the score ---------------------------------------------------------------------------


class ScoreNote(BaseModel):
    bar: int = Field(ge=0)
    start: int = Field(ge=0, description="Position in the bar, in 16th notes")
    dur: int = Field(ge=1, description="Length in 16th notes")
    pitch: int = Field(ge=0, le=127)
    syl: str = Field(default="", description="The lyric syllable sung on this note, if any")


class SongScore(BaseModel):
    description: str
    caption: str
    bpm: float = Field(ge=30, le=300)
    key: str
    beats_per_bar: int = 4
    bars: int = Field(ge=1, le=512)
    sections: list[Section]
    chords: list[str]
    melody: list[ScoreNote] = Field(default_factory=list)
    lyrics: str = ""
    stems: list[PlannedStem] = Field(default_factory=list)
    source: str = "rule-score"
    notes: str = ""

    @property
    def steps_per_bar(self) -> int:
        return self.beats_per_bar * 4

    def key_obj(self) -> Key:
        return Key(self.key)

    def to_plan(self, *, include_vocals: bool = True) -> ArrangementPlan:
        stems = [s for s in self.stems if include_vocals or s.track not in ("vocals", "backing_vocals")]
        names: list[str] = []
        fixed = []
        for s in stems:
            fixed.append(s.model_copy(update={"listens_to": list(names), "lyrics": self.lyrics if s.track == "vocals" else ""}))
            names.append(s.name)
        return ArrangementPlan(
            description=self.description,
            caption=self.caption,
            bpm=self.bpm,
            key=self.key,
            beats_per_bar=self.beats_per_bar,
            bars=self.bars,
            sections=self.sections,
            stems=fixed,
            source=self.source,
            notes=self.notes,
        )

    def melody_strings(self) -> list[str]:
        """The melody as one note string per bar, the form the language model writes."""
        key = self.key_obj()
        out = []
        for b in range(self.bars):
            notes = sorted((n for n in self.melody if n.bar == b), key=lambda n: n.start)
            toks, pos = [], 0
            for n in notes:
                if n.start > pos:
                    toks.append(f"r:{n.start - pos}")
                toks.append(f"{midi_to_name(n.pitch, key)}:{n.dur}")
                pos = n.start + n.dur
            if pos < self.steps_per_bar:
                toks.append(f"r:{self.steps_per_bar - pos}")
            out.append(" ".join(toks))
        return out


def parse_melody_bar(text: str, bar: int, steps: int) -> list[ScoreNote]:
    """'G4:4 F4:2 r:2 Eb4:8' -> notes. Durations are 16th notes and must fill the bar."""
    notes, pos = [], 0
    for tok in text.split():
        if ":" not in tok:
            raise ValueError(f"bar {bar + 1}: {tok!r} needs a length, like 'Eb4:4'")
        name, dur_s = tok.rsplit(":", 1)
        try:
            dur = int(dur_s)
        except ValueError:
            raise ValueError(f"bar {bar + 1}: length in {tok!r} must be a whole number of 16th notes") from None
        if dur < 1:
            raise ValueError(f"bar {bar + 1}: length in {tok!r} must be at least 1")
        if name.lower() not in ("r", "rest", "z"):
            notes.append(ScoreNote(bar=bar, start=pos, dur=dur, pitch=note_to_midi(name)))
        pos += dur
    if pos != steps:
        raise ValueError(f"bar {bar + 1}: lengths add up to {pos} 16th notes; a bar has {steps}")
    return notes


# -- theory check ------------------------------------------------------------------------


def check_score(score: SongScore) -> tuple[list[str], dict[str, Any]]:
    """Return (errors, stats). Errors make the score unusable; stats go in the report."""
    errors: list[str] = []
    try:
        key = score.key_obj()
    except ValueError as e:
        return [str(e)], {}
    scale = set(key.scale)
    if len(score.chords) != score.bars:
        errors.append(f"there are {len(score.chords)} chords; give exactly one per bar ({score.bars})")
    dominant_root = (key.root + 7) % 12
    for i, c in enumerate(score.chords):
        try:
            root, iv = parse_chord(c)
        except ValueError as e:
            errors.append(f"bar {i + 1}: {e}")
            continue
        tones = {(root + x) % 12 for x in iv}
        allowed = set(scale)
        if key.minor and root == dominant_root:
            allowed.add((key.root + 11) % 12)  # the major V chord of harmonic minor
        outside = tones - allowed
        if outside:
            errors.append(
                f"bar {i + 1}: chord {c} has {', '.join(key.pc_name(p) for p in sorted(outside))}, "
                f"outside {key.name}"
            )
    # Sections must cover the song in order without gaps.
    pos = 0
    for s in sorted(score.sections, key=lambda s: s.start_bar):
        if s.start_bar != pos:
            errors.append(f"section {s.name!r} starts at bar {s.start_bar + 1}; the previous one ends at bar {pos}")
        pos = s.start_bar + s.bars
    if pos != score.bars:
        errors.append(f"sections cover {pos} bars; the song has {score.bars}")
    # Melody: inside the bar, no overlaps, in a singable range, notes in the key or the bar's chord.
    in_scale = chord_tone_on_beat = on_beat = 0
    last_end: dict[int, int] = {}
    for n in sorted(score.melody, key=lambda n: (n.bar, n.start)):
        if n.bar >= score.bars:
            errors.append(f"a melody note is in bar {n.bar + 1}; the song has {score.bars} bars")
            continue
        if n.start + n.dur > score.steps_per_bar:
            errors.append(f"bar {n.bar + 1}: a note runs past the end of the bar")
        if n.start < last_end.get(n.bar, 0):
            errors.append(f"bar {n.bar + 1}: melody notes overlap; the melody is one voice")
        last_end[n.bar] = n.start + n.dur
        if not (45 <= n.pitch <= 84):
            errors.append(f"bar {n.bar + 1}: {midi_to_name(n.pitch, key)} is outside the singable range A2 to C6")
        bar_chord: set[int] = set()
        if n.bar < len(score.chords):
            try:
                bar_chord = chord_pcs(score.chords[n.bar])
            except ValueError:
                pass
        pc = n.pitch % 12
        if pc in scale:
            in_scale += 1
        elif pc not in bar_chord:
            errors.append(f"bar {n.bar + 1}: melody note {midi_to_name(n.pitch, key)} is outside {key.name} and the chord")
        if n.start % 4 == 0:
            on_beat += 1
            chord_tone_on_beat += pc in bar_chord
    total = len(score.melody)
    stats = {
        "melody_notes": total,
        "pct_melody_in_scale": round(100 * in_scale / total, 1) if total else None,
        "pct_chord_tones_on_beats": round(100 * chord_tone_on_beat / on_beat, 1) if on_beat else None,
        "distinct_chords": len(set(score.chords)),
    }
    return errors, stats


# -- rule-based score ----------------------------------------------------------------------

HEAVY = re.compile(r"metal|djent|hardcore|punk|grunge|hard rock|distort", re.I)

# Degrees of the key (semitones above the root) and chord quality, per section type.
MINOR_PROGRESSIONS = {
    "intro": [(0, "m"), (8, ""), (3, ""), (10, "")],
    "verse": [(0, "m"), (0, "m"), (8, ""), (10, "")],
    "chorus": [(8, ""), (3, ""), (10, ""), (0, "m")],
    "bridge": [(5, "m"), (8, ""), (7, ""), (7, "")],
    "outro": [(0, "m"), (10, ""), (8, ""), (0, "m")],
}
MAJOR_PROGRESSIONS = {
    "intro": [(0, ""), (7, ""), (9, "m"), (5, "")],
    "verse": [(0, ""), (9, "m"), (5, ""), (7, "")],
    "chorus": [(5, ""), (7, ""), (0, ""), (9, "m")],
    "bridge": [(2, "m"), (5, ""), (7, ""), (7, "")],
    "outro": [(5, ""), (7, ""), (0, ""), (0, "")],
}
RHYTHMS = [
    [4, 4, 4, 4],
    [2, 2, 4, 2, 2, 4],
    [3, 3, 2, 4, 4],
    [4, 2, 2, 8],
    [2, 2, 2, 2, 8],
]


def _section_kind(name: str) -> str:
    n = name.lower()
    for k in ("intro", "verse", "chorus", "bridge", "outro"):
        if k in n:
            return k
    return "verse"


def default_stems(description: str, lyrics: str) -> list[PlannedStem]:
    from .planner import rule_plan

    plan = rule_plan(description, bars=4, lyrics=lyrics)
    return plan.stems


def rule_score(
    description: str,
    *,
    bpm: float | None = None,
    key: str | None = None,
    beats_per_bar: int = 4,
    bars: int = 16,
    lyrics: str = "",
    seed: int = 0,
    stems: list[PlannedStem] | None = None,
    sections: list[dict[str, Any]] | None = None,
) -> SongScore:
    """A simple, valid score: stock progressions per section and a chord-tone melody.
    sections, when given, fixes the song's form (name, start_bar, bars) and its length."""
    from .planner import rule_plan

    if sections:
        bars = sum(int(x["bars"]) for x in sections)
    base = rule_plan(description, bpm=bpm, key=key, beats_per_bar=beats_per_bar, bars=bars, lyrics=lyrics, max_stems=5)
    k = Key(base.key)
    heavy = bool(HEAVY.search(description))
    progs = MINOR_PROGRESSIONS if k.minor else MAJOR_PROGRESSIONS
    rng = np.random.default_rng(seed)
    if not sections:
        sections = _sections_for(bars)
    chords: list[str] = []
    kinds: list[str] = []
    for s in sections:
        prog = progs[_section_kind(s["name"])]
        for i in range(s["bars"]):
            deg, q = prog[i % len(prog)]
            chords.append(k.pc_name((k.root + deg) % 12) + ("5" if heavy else q))
            kinds.append(_section_kind(s["name"]))
    steps = beats_per_bar * 4
    scale = sorted(set(k.scale))
    melody: list[ScoreNote] = []
    prev = 60 + k.root if 60 + k.root <= 67 else 48 + k.root
    for b in range(bars):
        if kinds[b] == "intro" and bars > 4:
            continue
        rhythm = RHYTHMS[int(rng.integers(len(RHYTHMS)))]
        if sum(rhythm) != 16:
            continue
        reps = steps // 16
        pos = 0
        root_pc, iv = parse_chord(chords[b])
        tones = chord_pcs(chords[b])
        if len(iv) == 2:  # power chord: the melody still outlines the key's triad
            tones.add(next(p for p in scale if (p - root_pc) % 12 in (3, 4)))
        for _ in range(reps):
            for j, d in enumerate(rhythm):
                if j == len(rhythm) - 1 and rng.random() < 0.35:
                    pos += d  # breathe
                    continue
                want_chord = pos % 4 == 0
                cands = [m for m in range(57, 75) if (m % 12 in tones if want_chord else m % 12 in scale) and m != prev]
                near = [m for m in cands if abs(m - prev) <= (7 if want_chord else 4)] or cands
                near.sort(key=lambda m: (abs(m - prev), m))
                pick = near[min(len(near) - 1, int(rng.integers(0, 2)))]
                melody.append(ScoreNote(bar=b, start=pos, dur=d, pitch=pick))
                prev = pick
                pos += d
    return SongScore(
        description=description,
        caption=base.caption,
        bpm=base.bpm,
        key=k.name,
        beats_per_bar=beats_per_bar,
        bars=bars,
        sections=[Section(**s) for s in sections],
        chords=chords,
        melody=melody,
        lyrics=lyrics,
        stems=stems if stems is not None else base.stems,
        source="rule-score",
    )


# -- ABC writer ------------------------------------------------------------------------------


def _abc_len(d: int) -> str:
    return "" if d == 1 else str(d)


def _abc_pitch(midi: int, key: Key, state: dict[tuple[str, int], int]) -> str:
    letter, alt, octave = key.spell(midi)
    current = state.get((letter, octave), key.signature.get(letter, 0))
    acc = ""
    if alt != current:
        acc = {1: "^", -1: "_", 0: "=", 2: "^^", -2: "__"}[alt]
        state[(letter, octave)] = alt
    if octave >= 5:
        name = letter.lower() + "'" * (octave - 5)
    else:
        name = letter + "," * (4 - octave)
    return acc + name


def abc_voice(
    events: list[tuple[int, int, list[int]]],
    *,
    key: Key,
    bars: int,
    steps_per_bar: int,
    chords: list[str] | None = None,
    bars_per_line: int = 4,
) -> str:
    """Write one ABC voice. events: (absolute 16th step, length, MIDI notes sounding together).
    Notes are cut at bar lines; chord symbols go at the start of each bar where the chord changes."""
    by_bar: dict[int, list[tuple[int, int, list[int]]]] = {}
    for start, dur, pitches in events:
        b, pos = divmod(start, steps_per_bar)
        dur = min(dur, steps_per_bar - pos)
        if b < bars and dur > 0:
            by_bar.setdefault(b, []).append((pos, dur, pitches))
    lines, line = [], []
    last_chord = None
    for b in range(bars):
        state: dict[tuple[str, int], int] = {}
        toks: list[str] = []
        pos = 0
        chord_mark = ""
        if chords and b < len(chords) and chords[b] != last_chord:
            chord_mark = f'"{chords[b]}"'
            last_chord = chords[b]
        for s, d, ps in sorted(by_bar.get(b, []), key=lambda e: e[0]):
            if s < pos:  # overlaps are dropped: one voice plays one thing at a time
                continue
            if s > pos:
                toks.append(chord_mark + "z" + _abc_len(s - pos))
                chord_mark = ""
            notes = [_abc_pitch(p, key, state) for p in sorted(ps)]
            body = notes[0] if len(notes) == 1 else "[" + "".join(notes) + "]"
            toks.append(chord_mark + body + _abc_len(d))
            chord_mark = ""
            pos = s + d
        if pos < steps_per_bar:
            toks.append(chord_mark + "z" + _abc_len(steps_per_bar - pos))
        line.append(" ".join(toks) + " |")
        if len(line) == bars_per_line:
            lines.append(" ".join(line))
            line = []
    if line:
        lines.append(" ".join(line))
    if lines:
        lines[-1] = lines[-1][:-1] + "]"  # final bar line
    return "\n".join(lines)


def abc_header(score: SongScore, title: str) -> list[str]:
    return [
        "X:1",
        f"T:{title}",
        f"M:{score.beats_per_bar}/4",
        "L:1/16",
        f"Q:1/4={int(round(score.bpm))}",
        f"K:{score.key_obj().abc}",
    ]


def score_to_abc(score: SongScore, title: str = "") -> str:
    """The lead sheet: one melody voice with chord names, sections as comments."""
    key = score.key_obj()
    spb = score.steps_per_bar
    events = [(n.bar * spb + n.start, n.dur, [n.pitch]) for n in score.melody]
    body = abc_voice(events, key=key, bars=score.bars, steps_per_bar=spb, chords=score.chords)
    out = abc_header(score, title or score.caption[:60] or "Untitled")
    out.append("% Sections: " + ", ".join(f"{s.name} (bars {s.start_bar + 1}-{s.start_bar + s.bars})" for s in score.sections))
    out.append('V:1 name="vocal"')
    out.append(body)
    return "\n".join(out) + "\n"


# -- language-model score planner -----------------------------------------------------------

SCORE_PROMPT = f"""You write songs as lead sheets for a music app. Every instrument stem is
later built from your lead sheet, so it must be correct music theory.

Reply with JSON only, in exactly this shape:
{{
  "caption": "short style description (genre, mood, era, production, voice)",
  "bpm": number, "key": "C minor" style key, "beats_per_bar": 4, "bars": integer,
  "sections": [{{"name": "intro", "start_bar": 0, "bars": 4}}, ...],
  "chords": ["one chord symbol per bar, e.g. Cm, Ab, Eb, Bb, G, C5, Fm7"],
  "melody": ["one string per bar of notes and rests, e.g. 'G4:4 F4:2 Eb4:2 D4:8' or 'r:16'"],
  "stems": [
    {{"name": "unique short name", "track": one of {list(ACE_TRACKS)},
      "prompt": "what this stem should sound like, in plain words"}}
  ]
}}
Rules:
- "chords" and "melody" each have exactly one entry per bar.
- Melody tokens are NOTE:LENGTH with LENGTH in 16th notes; "r" is a rest. Each bar's lengths
  add up to beats_per_bar x 4 (16 in 4/4). Notes like Eb4, F#3; C4 is middle C.
- Every chord and melody note stays in the key. In a minor key the major V chord is allowed.
  Power chords (C5) suit heavy styles.
- The melody is one singable line between A2 and C6: mostly chord tones on the beats,
  steps and small leaps, a clear hook in the chorus that repeats. Rest in the intro if instrumental.
- Sections cover every bar in order (intro, verse, chorus, bridge, outro as needed).
- 3 to 6 stems, rhythm first (drums, bass), then harmony, then lead. Add a vocals stem only if
  lyrics are given. Keep prompts under 200 characters.
- Keep any bpm, key, metre or length the user fixed exactly."""


class ScorePlanner:
    """Writes a song score with the local language model, checked and repaired."""

    def __init__(self, planner: Planner):
        self.planner = planner

    def plan(
        self,
        description: str,
        *,
        bpm: float | None = None,
        key: str | None = None,
        beats_per_bar: int = 4,
        bars: int = 16,
        lyrics: str = "",
        attempts: int = 3,
        seed: int = 0,
    ) -> tuple[SongScore, dict[str, Any]]:
        """Returns the score and a log of attempts (errors per try) for the report."""
        log: dict[str, Any] = {"attempts": [], "used": "rule-score"}
        fixed: dict[str, Any] = {"bars": bars, "beats_per_bar": beats_per_bar}
        if bpm is not None:
            fixed["bpm"] = bpm
        if key is not None:
            fixed["key"] = key
        if self.planner.s.backend != "real":
            return rule_score(description, bpm=bpm, key=key, beats_per_bar=beats_per_bar, bars=bars, lyrics=lyrics, seed=seed), log

        user = f"Song description: {description}\nFixed by the user: {json.dumps(fixed)}"
        if lyrics:
            user += f"\nLyrics (sing these in the verse and chorus):\n{lyrics}"
        messages = [{"role": "system", "content": SCORE_PROMPT}, {"role": "user", "content": user}]
        for _ in range(attempts):
            try:
                raw = self.planner._chat(messages)
            except Exception as e:  # noqa: BLE001
                log["attempts"].append({"errors": [f"language model unreachable: {e}"]})
                break
            try:
                score = self._from_json(_extract_json(raw), description, fixed, lyrics)
                errors, _ = check_score(score)
            except Exception as e:  # noqa: BLE001
                errors = [str(e)]
                score = None
            log["attempts"].append({"errors": errors[:20]})
            if score is not None and not errors:
                log["used"] = score.source
                return score, log
            problems = "\n".join(f"- {e}" for e in errors[:15])
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"That lead sheet has problems:\n{problems}\nFix them and reply with the whole corrected JSON only."})
        score = rule_score(description, bpm=bpm, key=key, beats_per_bar=beats_per_bar, bars=bars, lyrics=lyrics, seed=seed)
        score.notes = "Used the rule-based score because the language model's lead sheet failed the theory check."
        return score, log

    def _from_json(self, data: dict[str, Any], description: str, fixed: dict[str, Any], lyrics: str) -> SongScore:
        data.update(fixed)
        bpb = int(data.get("beats_per_bar", 4))
        steps = bpb * 4
        melody: list[ScoreNote] = []
        for i, bar_text in enumerate(data.get("melody") or []):
            melody += parse_melody_bar(str(bar_text), i, steps)
        if len(data.get("melody") or []) != int(data["bars"]):
            raise ValueError(f"melody has {len(data.get('melody') or [])} bars; give exactly one string per bar ({data['bars']})")
        stems = []
        names: set[str] = set()
        for st in data.get("stems") or []:
            if st.get("track") not in ACE_TRACKS or not st.get("name") or st["name"] in names:
                continue
            names.add(st["name"])
            stems.append(PlannedStem(name=str(st["name"])[:40], track=st["track"], prompt=str(st.get("prompt") or st["track"])[:512]))
        if lyrics and not any(s.track == "vocals" for s in stems):
            stems.append(PlannedStem(name="vocals", track="vocals", prompt="lead vocal, clear and up front"))
        stems.sort(key=lambda s: ORDER.index(s.track))
        if not stems:
            stems = default_stems(description, lyrics)
        return SongScore(
            description=description,
            caption=str(data.get("caption") or description)[:200],
            bpm=float(data["bpm"]),
            key=Key(str(data["key"])).name,
            beats_per_bar=bpb,
            bars=int(data["bars"]),
            sections=[Section(**s) for s in data.get("sections") or []],
            chords=[str(c) for c in data.get("chords") or []],
            melody=melody,
            lyrics=lyrics,
            stems=stems,
            source=self.planner.model_registry_id,
        )
