"""The MIDI master (Milestone 1c): one multi-track MIDI file holds the whole song.

Every part (drums, bass, guitars, pads, the vocal melody with its lyrics) sits in one
type-1 MIDI file on one tempo and one bar grid, with the key and the section names as
meta events. The part scores (ABC) that the music models read are made from this file,
so every stem starts from the same notes on the same grid.

The reader takes the file back in, so the master can be edited in any DAW and the
test run again from the edited file (`faw m1c --midi song.mid`).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

from .arrange import Note, Part, midi_bytes
from .score import MAJOR, MINOR, Key, SongScore

GM_TRACKS = [
    # (lowest program, highest program, ACE track)
    (0, 7, "keyboard"),
    (8, 15, "keyboard"),
    (16, 23, "keyboard"),
    (24, 31, "guitar"),
    (32, 39, "bass"),
    (40, 51, "strings"),
    (52, 54, "vocals"),
    (55, 55, "fx"),
    (56, 63, "brass"),
    (64, 79, "woodwinds"),
    (80, 95, "synth"),
    (96, 103, "fx"),
    (104, 127, "fx"),
]


def key_sharps(key: Key) -> int:
    """Sharps (positive) or flats (negative) in the key signature."""
    return sum(key.signature.values())


def song_midi_bytes(score: SongScore, parts: list[Part]) -> bytes:
    key = score.key_obj()
    markers = [(s.start_bar * score.steps_per_bar, s.name) for s in score.sections]
    return midi_bytes(parts, score.bpm, score.beats_per_bar, key_sharps=key_sharps(key), minor=key.minor, markers=markers, text=score.caption)


def write_song_midi(path: str | Path, score: SongScore, parts: list[Part]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(song_midi_bytes(score, parts))


# -- reader ---------------------------------------------------------------------------------


@dataclass
class MidiSong:
    bpm: float = 120.0
    beats_per_bar: int = 4
    key: str | None = None
    markers: list[tuple[int, str]] = field(default_factory=list)  # (16th step, name)
    parts: list[Part] = field(default_factory=list)
    caption: str = ""  # the first text event of the first track

    @property
    def steps(self) -> int:
        return max((n.start + n.dur for p in self.parts for n in p.notes), default=0)


def _read_vlq(data: bytes, i: int) -> tuple[int, int]:
    n = 0
    while True:
        b = data[i]
        i += 1
        n = (n << 7) | (b & 0x7F)
        if not b & 0x80:
            return n, i


def read_midi(source: str | Path | bytes) -> MidiSong:
    """Read a type-0 or type-1 standard MIDI file into parts on the 16th-note grid.
    Tempo, metre and key come from the first such events; later changes are ignored."""
    data = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    if data[:4] != b"MThd":
        raise ValueError("Not a standard MIDI file (no MThd header)")
    hlen = struct.unpack(">I", data[4:8])[0]
    _fmt, ntracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE-timed MIDI files are not supported; save it with beats (PPQ) timing")
    per_step = division / 4
    song = MidiSong()
    seen_tempo = seen_metre = seen_key = False
    i = 8 + hlen
    for _ in range(ntracks):
        if data[i : i + 4] != b"MTrk":
            break
        tlen = struct.unpack(">I", data[i + 4 : i + 8])[0]
        j, end = i + 8, i + 8 + tlen
        i = end
        tick, status = 0, 0
        name = ""
        prompt = ""
        program = 0
        open_notes: dict[tuple[int, int], tuple[int, int, str]] = {}
        notes: dict[int, list[Note]] = {}
        pending_lyric = ""
        programs: dict[int, int] = {}
        while j < end:
            delta, j = _read_vlq(data, j)
            tick += delta
            b = data[j]
            if b == 0xFF:
                kind = data[j + 1]
                ln, j = _read_vlq(data, j + 2)
                body = data[j : j + ln]
                j += ln
                if kind == 0x51 and not seen_tempo and ln == 3:
                    song.bpm = round(60_000_000 / int.from_bytes(body, "big"), 3)
                    seen_tempo = True
                elif kind == 0x58 and not seen_metre and ln >= 2:
                    song.beats_per_bar = body[0] * 4 // (2 ** body[1]) or 4
                    seen_metre = True
                elif kind == 0x59 and not seen_key and ln == 2:
                    sf = body[0] - 256 if body[0] > 127 else body[0]
                    song.key = _key_from_signature(sf, bool(body[1]))
                    seen_key = True
                elif kind == 0x06:
                    song.markers.append((round(tick / per_step), body.decode("utf-8", "replace").strip()))
                elif kind == 0x03 and not name:
                    name = body.decode("utf-8", "replace").strip()
                elif kind == 0x01 and not prompt:
                    prompt = body.decode("utf-8", "replace").strip()
                elif kind == 0x05:
                    pending_lyric = body.decode("utf-8", "replace").strip()
                continue
            if b in (0xF0, 0xF7):
                ln, j = _read_vlq(data, j + 1)
                j += ln
                continue
            if b & 0x80:
                status = b
                j += 1
            hi, ch = status & 0xF0, status & 0x0F
            if hi in (0xC0, 0xD0):
                if hi == 0xC0:
                    programs[ch] = data[j]
                    program = data[j]
                j += 1
                continue
            a, v = data[j], data[j + 1]
            j += 2
            if hi == 0x90 and v > 0:
                open_notes[(ch, a)] = (tick, v, pending_lyric)
                pending_lyric = ""
            elif hi == 0x80 or (hi == 0x90 and v == 0):
                if (ch, a) in open_notes:
                    t0, vel, lyr = open_notes.pop((ch, a))
                    s0 = round(t0 / per_step)
                    s1 = max(s0 + 1, round(tick / per_step))
                    notes.setdefault(ch, []).append(Note(s0, s1 - s0, a, vel, lyr))
        for ch, ns in sorted(notes.items()):
            drum = ch == 9
            prog = programs.get(ch, program)
            pname = name or ("drums" if drum else f"part {len(song.parts) + 1}")
            if len(notes) > 1:
                pname = f"{pname} ch{ch + 1}"
            track = "drums" if drum else _track_for(pname, prog, ns)
            song.parts.append(Part(pname, track, prog, drum, sorted(ns, key=lambda n: (n.start, n.pitch)), prompt))
        if not notes and prompt and not song.caption:
            song.caption = prompt
    song.markers.sort()
    return song


def _key_from_signature(sf: int, minor: bool) -> str:
    major_names = {-7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F", 0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#"}
    minor_names = {-7: "Ab", -6: "Eb", -5: "Bb", -4: "F", -3: "C", -2: "G", -1: "D", 0: "A", 1: "E", 2: "B", 3: "F#", 4: "C#", 5: "G#", 6: "D#", 7: "A#"}
    return f"{(minor_names if minor else major_names)[max(-7, min(7, sf))]} {'minor' if minor else 'major'}"


def _track_for(name: str, program: int, notes: list[Note]) -> str:
    n = name.lower()
    for word, track in (
        ("vocal", "vocals"), ("voice", "vocals"), ("sing", "vocals"), ("lead vox", "vocals"),
        ("drum", "drums"), ("bass", "bass"), ("guitar", "guitar"), ("piano", "keyboard"),
        ("keys", "keyboard"), ("string", "strings"), ("synth", "synth"), ("pad", "synth"),
        ("brass", "brass"), ("horn", "brass"), ("flute", "woodwinds"), ("perc", "percussion"),
    ):
        if word in n:
            return track
    if any(x.lyric for x in notes):
        return "vocals"
    return next((t for lo, hi, t in GM_TRACKS if lo <= program <= hi), "synth")


# -- MIDI to a song score --------------------------------------------------------------------

TEMPLATES = [(iv, q) for iv, q in (((0, 4, 7), ""), ((0, 3, 7), "m"), ((0, 7), "5"), ((0, 3, 6), "dim"))]


def estimate_key(parts: list[Part]) -> str:
    """The major or minor key whose scale holds the most note time (minor wins a tie)."""
    weight = [0.0] * 12
    for p in parts:
        if not p.is_drum:
            for n in p.notes:
                weight[n.pitch % 12] += n.dur
    best, name = -1.0, "C major"
    for root in range(12):
        for scale, minor in ((MINOR, True), (MAJOR, False)):
            w = sum(weight[(root + i) % 12] for i in scale) + (weight[root] * 0.5) + (0.01 if minor else 0)
            if w > best:
                best = w
                name = f"{Key('C major').pc_name(root)} {'minor' if minor else 'major'}"
    return name


def chords_per_bar(parts: list[Part], bars: int, steps_per_bar: int, key: Key) -> list[str]:
    """One chord name per bar from the harmony parts (not drums or vocals), by template match."""
    out: list[str] = []
    last = key.pc_name(key.root) + ("m" if key.minor else "")
    for b in range(bars):
        w = [0.0] * 12
        lo_pitch = 999
        lo_pc = None
        for p in parts:
            if p.is_drum or p.track in ("vocals", "backing_vocals"):
                continue
            for n in p.notes:
                a, z = max(n.start, b * steps_per_bar), min(n.start + n.dur, (b + 1) * steps_per_bar)
                if z > a:
                    w[n.pitch % 12] += z - a
                    if n.pitch < lo_pitch:
                        lo_pitch, lo_pc = n.pitch, n.pitch % 12
        if not any(w):
            out.append(last)
            continue
        best, sym = -math.inf, last
        for root in range(12):
            for iv, q in TEMPLATES:
                pcs = {(root + i) % 12 for i in iv}
                score = sum(w[pc] for pc in pcs) - 0.6 * sum(w[pc] for pc in range(12) if pc not in pcs)
                score += 0.3 * sum(w) * (root == lo_pc) + (0.05 if root in key.scale else 0)
                if q == "5":
                    score -= 0.05 * sum(w)  # prefer a full triad when the third is there
                if score > best:
                    best, sym = score, key.pc_name(root) + q
        out.append(sym)
        last = sym
    return out


STEM_PROMPTS = {
    "vocals": "lead vocal, clear and up front",
    "backing_vocals": "backing vocals",
    "drums": "drum kit",
    "bass": "bass guitar",
    "guitar": "guitar",
    "keyboard": "piano and keys",
    "strings": "string section",
    "synth": "synth",
    "brass": "brass section",
    "woodwinds": "woodwinds",
    "percussion": "percussion",
    "fx": "sound effects and textures",
}


def score_from_midi(song: MidiSong, description: str, caption: str = "") -> tuple[SongScore, list[Part]]:
    """A song score and its parts from a MIDI master: sections from markers, chords from
    the harmony parts, the melody and lyrics from the vocal part."""
    from .models.base import ACE_TRACKS
    from .planner import PlannedStem, Section
    from .score import ScoreNote

    spb = song.beats_per_bar * 4
    bars = max(1, math.ceil(song.steps / spb))
    key = Key(song.key or estimate_key(song.parts))
    starts: list[tuple[int, str]] = []
    for step, name in song.markers:
        b = min(bars - 1, round(step / spb))
        if name and (not starts or b > starts[-1][0]):
            starts.append((b, name))
    if not starts or starts[0][0] != 0:
        starts.insert(0, (0, "intro" if starts else "main"))
    sections = [Section(name=n, start_bar=b, bars=(starts[i + 1][0] if i + 1 < len(starts) else bars) - b) for i, (b, n) in enumerate(starts)]

    parts: list[Part] = []
    names: set[str] = set()
    for p in song.parts[:12]:
        track = p.track if p.track in ACE_TRACKS else "synth"
        name = p.name[:40] or track
        k = 2
        while name in names:
            name = f"{p.name[:36]} {k}"
            k += 1
        names.add(name)
        parts.append(Part(name, track, p.program, p.is_drum, p.notes, p.prompt))
    vocal = next((p for p in parts if p.track == "vocals"), None)

    melody: list[ScoreNote] = []
    end = -1
    for n in sorted(vocal.notes, key=lambda n: (n.start, -n.pitch)) if vocal else []:
        if n.start < end:
            continue  # one line at a time
        b, at = divmod(n.start, spb)
        melody.append(ScoreNote(bar=b, start=at, dur=max(1, min(n.dur, spb - at)), pitch=n.pitch, syl=n.lyric))
        end = n.start + n.dur
    lyrics = lyrics_from_melody(melody, sections, spb)
    stems = [PlannedStem(name=p.name, track=p.track, prompt=(p.prompt or STEM_PROMPTS.get(p.track, p.track))[:512]) for p in parts]
    score = SongScore(
        description=description,
        caption=(caption or song.caption or description)[:200],
        bpm=song.bpm,
        key=key.name,
        beats_per_bar=song.beats_per_bar,
        bars=bars,
        sections=sections,
        chords=chords_per_bar(parts, bars, spb, key),
        melody=melody,
        lyrics=lyrics,
        stems=stems,
        source="midi",
    )
    return score, parts


def lyrics_from_melody(melody: list, sections: list, steps_per_bar: int) -> str:
    """Lyrics text with a [Tag] per section and a line per sung phrase (a rest of a beat
    or more ends a line). Empty when no note carries a syllable."""
    if not any(n.syl for n in melody):
        return ""
    blocks: list[str] = []
    for s in sections:
        lo, hi = s.start_bar, s.start_bar + s.bars
        lines: list[str] = []
        cur, last_end = "", None
        for n in melody:
            if not (lo <= n.bar < hi) or not n.syl:
                continue
            at = n.bar * steps_per_bar + n.start
            if last_end is not None and at - last_end >= 4 and cur:
                lines.append(cur.strip())
                cur = ""
            if cur and not cur.endswith("-"):
                cur += " "
            cur = cur[:-1] if cur.endswith("-") else cur
            cur += n.syl
            last_end = at + n.dur
        if cur:
            lines.append(cur.rstrip("-").strip())
        tag = "[" + s.name[:1].upper() + s.name[1:] + "]"
        blocks.append("\n".join([tag] + lines))
    return "\n\n".join(blocks)
