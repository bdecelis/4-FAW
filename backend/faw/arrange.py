"""Rule arranger: turns a song score into one part per stem, as notes.

Every part is built from the score's chords and melody, so every stem is in the
score's key and on its grid. The parts are deliberately plain (roots, power chords,
held chords, stock drum patterns): they are guides for the music model to restyle,
not finished parts. Parts are written as a standard MIDI file and, for pitched
parts, as ABC.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

from .planner import PlannedStem
from .score import HEAVY, SongScore, abc_header, abc_voice, parse_chord

# General MIDI drum notes.
KICK, SNARE, HAT, OPEN_HAT, CRASH, RIDE, SHAKER = 36, 38, 42, 46, 49, 51, 70


@dataclass
class Note:
    start: int  # absolute 16th step
    dur: int  # 16th steps
    pitch: int
    vel: int = 96
    lyric: str = ""  # the syllable sung on this note (vocal parts); "-" at the end carries on the word


@dataclass
class Part:
    name: str
    track: str
    program: int  # General MIDI program, 0-127
    is_drum: bool = False
    notes: list[Note] = field(default_factory=list)
    prompt: str = ""  # what the stem should sound like; kept in the MIDI file as a text event

    @property
    def pitched(self) -> bool:
        return not self.is_drum and bool(self.notes)


def _in_range(pc: int, lo: int, hi: int) -> int:
    """The lowest MIDI note with pitch class pc that is >= lo (and <= hi if possible)."""
    m = lo + (pc - lo) % 12
    return m if m <= hi else m - 12


def _style(score: SongScore) -> str:
    text = f"{score.description} {score.caption}"
    return "heavy" if HEAVY.search(text) else "pop"


def _section_at(score: SongScore, bar: int) -> str:
    for s in score.sections:
        if s.start_bar <= bar < s.start_bar + s.bars:
            return s.name.lower()
    return ""


def _section_starts(score: SongScore) -> set[int]:
    return {s.start_bar for s in score.sections}


def drums(score: SongScore, style: str) -> list[Note]:
    spb = score.steps_per_bar
    out: list[Note] = []
    starts = _section_starts(score)
    for b in range(score.bars):
        o = b * spb
        sec = _section_at(score, b)
        big = "chorus" in sec or "bridge" in sec
        if b in starts:
            out.append(Note(o, 8, CRASH, 110))
        for s in range(spb):
            beat, sub = divmod(s, 4)
            if style == "heavy":
                if big and s % 2 == 0:
                    out.append(Note(o + s, 1, KICK, 112))  # double kick, 8ths
                elif not big and s in (0, 3, 8, 10):
                    out.append(Note(o + s, 1, KICK, 112))
                if sub == 0 and beat % 2 == 1:
                    out.append(Note(o + s, 1, SNARE, 120))
                if s % 2 == 0:
                    out.append(Note(o + s, 1, RIDE if big else HAT, 80 if sub else 92))
            else:
                if s in (0, 8, 10):
                    out.append(Note(o + s, 1, KICK, 104))
                if sub == 0 and beat % 2 == 1:
                    out.append(Note(o + s, 1, SNARE, 108))
                if s % 2 == 0:
                    out.append(Note(o + s, 1, OPEN_HAT if (big and sub == 2) else HAT, 72 if sub else 86))
    return out


def bass(score: SongScore, style: str) -> list[Note]:
    spb = score.steps_per_bar
    out: list[Note] = []
    for b, sym in enumerate(score.chords):
        root, iv = parse_chord(sym)
        r = _in_range(root, 28, 45)
        fifth = r + 7
        o = b * spb
        if style == "heavy":
            for s in range(0, spb, 2):
                out.append(Note(o + s, 2, fifth if s == spb - 2 else r, 104 if s % 4 == 0 else 92))
        else:
            for s, p, d in ((0, r, 6), (6, r, 2), (8, r, 4), (12, fifth if 7 in iv else r, 4)):
                if s < spb:
                    out.append(Note(o + s, min(d, spb - s), p, 100))
    return out


def guitar(score: SongScore, style: str) -> list[Note]:
    spb = score.steps_per_bar
    out: list[Note] = []
    for b, sym in enumerate(score.chords):
        root, iv = parse_chord(sym)
        o = b * spb
        if style == "heavy":
            r = _in_range(root, 40, 52)
            voicing = [r, r + 7, r + 12]  # power chord
            for s in range(0, spb, 2):
                accent = s % 8 == 0
                for p in voicing:
                    out.append(Note(o + s, 2, p, 110 if accent else 88))
        else:
            r = _in_range(root, 52, 63)
            voicing = sorted({r + i for i in iv if i < 12})
            for s in range(0, spb, 4):
                for p in voicing:
                    out.append(Note(o + s, 4, p, 90))
    return out


def held_chords(score: SongScore, lo: int, hi: int, vel: int = 80) -> list[Note]:
    spb = score.steps_per_bar
    out: list[Note] = []
    for b, sym in enumerate(score.chords):
        root, iv = parse_chord(sym)
        r = _in_range(root, lo, hi)
        tones = [r + i for i in iv if i < 12]
        if len(tones) == 2:  # a power chord: add the third the key gives it, so pads still sound like chords
            scale = score.key_obj().scale
            third = next((i for i in (3, 4) if (root + i) % 12 in scale), None)
            if third is not None:
                tones.append(r + third)
        for p in sorted(set(tones)):
            out.append(Note(b * spb, spb, p, vel))
    return out


def melody(score: SongScore, shift: int = 0) -> list[Note]:
    spb = score.steps_per_bar
    return [Note(n.bar * spb + n.start, n.dur, n.pitch + shift, 100, n.syl if shift == 0 else "") for n in score.melody]


def percussion(score: SongScore) -> list[Note]:
    spb = score.steps_per_bar
    return [Note(b * spb + s, 1, SHAKER, 70 if s % 2 else 90) for b in range(score.bars) for s in range(spb)]


PROGRAMS = {
    # track: (pop program, heavy program)
    "bass": (33, 34),
    "guitar": (25, 30),
    "keyboard": (0, 0),
    "strings": (48, 48),
    "synth": (89, 89),
    "brass": (61, 61),
    "woodwinds": (73, 73),
    "vocals": (54, 54),
    "backing_vocals": (52, 52),
    "fx": (95, 95),
}


def arrange(score: SongScore, stems: list[PlannedStem]) -> list[Part]:
    """One part per planned stem."""
    style = _style(score)
    parts: list[Part] = []
    for st in stems:
        before = len(parts)
        t = st.track
        heavy_i = 1 if style == "heavy" else 0
        prompt = st.prompt.lower()
        if t == "drums":
            parts.append(Part(st.name, t, 0, True, drums(score, style)))
        elif t == "percussion":
            parts.append(Part(st.name, t, 0, True, percussion(score)))
        elif t == "bass":
            parts.append(Part(st.name, t, PROGRAMS[t][heavy_i], notes=bass(score, style)))
        elif t == "guitar":
            parts.append(Part(st.name, t, PROGRAMS[t][heavy_i], notes=guitar(score, style)))
        elif t in ("vocals",):
            parts.append(Part(st.name, t, PROGRAMS[t][0], notes=melody(score)))
        elif t == "backing_vocals":
            parts.append(Part(st.name, t, PROGRAMS[t][0], notes=melody(score, -12)))
        elif t == "synth" and re.search(r"\blead\b|melody|arp", prompt):
            parts.append(Part(st.name, t, 81, notes=melody(score, 12 if score.melody and max(n.pitch for n in score.melody) < 72 else 0)))
        elif t in ("keyboard", "strings", "synth", "brass", "woodwinds", "fx"):
            lo, hi = {"keyboard": (52, 63), "strings": (55, 66), "synth": (60, 71), "brass": (55, 66), "woodwinds": (64, 75), "fx": (72, 83)}[t]
            parts.append(Part(st.name, t, PROGRAMS[t][0], notes=held_chords(score, lo, hi, 70 if t == "synth" else 80)))
        if len(parts) > before:
            parts[-1].prompt = st.prompt
    return parts


# -- MIDI writer -----------------------------------------------------------------------------

TPQ = 480
TICKS_PER_STEP = TPQ // 4


def _vlq(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _chunk(kind: bytes, data: bytes) -> bytes:
    return kind + struct.pack(">I", len(data)) + data


def _track(events: list[tuple[int, bytes]]) -> bytes:
    events = sorted(events, key=lambda e: (e[0], e[1][0] & 0xF0 == 0x90))  # note-offs before note-ons at a tick
    data, last = b"", 0
    for tick, msg in events:
        data += _vlq(tick - last) + msg
        last = tick
    data += _vlq(0) + b"\xff\x2f\x00"
    return _chunk(b"MTrk", data)


def _text(kind: int, text: str, limit: int = 120) -> bytes:
    data = text.encode("utf-8")[:limit]
    return bytes([0xFF, kind]) + _vlq(len(data)) + data


def midi_bytes(
    parts: list[Part],
    bpm: float,
    beats_per_bar: int = 4,
    *,
    key_sharps: int | None = None,
    minor: bool = False,
    markers: list[tuple[int, str]] | None = None,
    text: str = "",
) -> bytes:
    """A type-1 standard MIDI file: a tempo track (tempo, metre, key and section markers),
    then one track per part. Sung syllables go in as lyric events at their notes."""
    tempo = int(round(60_000_000 / bpm))
    meta = [
        (0, b"\xff\x51\x03" + tempo.to_bytes(3, "big")),
        (0, b"\xff\x58\x04" + bytes([beats_per_bar, 2, 24, 8])),
    ]
    if key_sharps is not None:
        meta.append((0, b"\xff\x59\x02" + bytes([key_sharps & 0xFF, 1 if minor else 0])))
    if text:
        meta.append((0, _text(0x01, text, 1000)))
    for step, name in markers or []:
        meta.append((step * TICKS_PER_STEP, _text(0x06, name)))
    tracks = [_track(meta)]
    channels = [c for c in range(16) if c != 9]
    ci = 0
    for p in parts:
        ch = 9 if p.is_drum else channels[ci % len(channels)]
        if not p.is_drum:
            ci += 1
        name = p.name.encode("utf-8")[:120]
        ev: list[tuple[int, bytes]] = [(0, b"\xff\x03" + _vlq(len(name)) + name)]
        if p.prompt:
            ev.append((0, _text(0x01, p.prompt, 1000)))
        if not p.is_drum:
            ev.append((0, bytes([0xC0 | ch, p.program & 0x7F])))
        for n in p.notes:
            on = n.start * TICKS_PER_STEP
            off = on + max(1, n.dur * TICKS_PER_STEP - (10 if not p.is_drum else 0))
            if n.lyric:
                ev.append((on, _text(0x05, n.lyric, 60)))
            ev.append((on, bytes([0x90 | ch, n.pitch & 0x7F, max(1, min(127, n.vel))])))
            ev.append((off, bytes([0x80 | ch, n.pitch & 0x7F, 0])))
        tracks.append(_track(ev))
    header = _chunk(b"MThd", struct.pack(">HHH", 1, len(tracks), TPQ))
    return header + b"".join(tracks)


def write_midi(path: str | Path, parts: list[Part], bpm: float, beats_per_bar: int = 4, **meta: object) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(midi_bytes(parts, bpm, beats_per_bar, **meta))  # type: ignore[arg-type]


def part_to_abc(part: Part, score: SongScore) -> str:
    """One pitched part as ABC (notes that start together become a chord)."""
    groups: dict[int, tuple[int, list[int]]] = {}
    for n in part.notes:
        d, ps = groups.get(n.start, (n.dur, []))
        groups[n.start] = (min(d, n.dur), ps + [n.pitch])
    events = [(s, d, ps) for s, (d, ps) in sorted(groups.items())]
    out = abc_header(score, f"{score.caption[:50]} - {part.name}")
    out.append(f'V:1 name="{part.name}"')
    out.append(abc_voice(events, key=score.key_obj(), bars=score.bars, steps_per_bar=score.steps_per_bar, chords=score.chords))
    return "\n".join(out) + "\n"
