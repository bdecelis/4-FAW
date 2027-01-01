"""Play a song at another tempo while the melody keeps its pace.

ACE Music 0.4.4 lets a cover follow a new tempo: "a song at 74 BPM becomes one at 148
without being sung twice as fast". Styles count the same melody differently, so the
melody keeps whichever of the new tempo, its half or its double is nearest to its own
pace, and its notes are counted anew (twice as long at 148, half as long at 37).

4-FAW does this to its MIDI master, not to the ABC score, so the Flash render, the
guides, the separators and the timing clean-up all stay on one tempo grid, whichever
Flash engine renders it.

With rewrite_parts (the default), the melody (and any vocal part) is counted anew and
the drums, bass and chord parts are written again by the arranger for the new tempo, so
the backing really moves at it. Without it every part is stretched as written, which
keeps parts edited in a DAW but sounds like the old tempo counted differently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .arrange import Note, Part, arrange
from .planner import Section
from .score import ScoreNote, SongScore

VOCAL_TRACKS = ("vocals", "backing_vocals")


class RetimeError(ValueError):
    pass


@dataclass
class Retimed:
    score: SongScore
    parts: list[Part]
    bpm: float  # the tempo the song now has
    factor: float  # how many times longer every note is, in beats: 1, 2 or 0.5
    old_bpm: float
    notes: list[str] = field(default_factory=list)

    @property
    def speed(self) -> float:
        """How many times faster the song plays than before (its length divides by this)."""
        return self.bpm / self.factor / self.old_bpm


def pace_factor(old_bpm: float, new_bpm: float) -> float:
    """How many times longer the melody's notes get, in beats: 2 when the new tempo is
    nearest to double the old one, 0.5 when nearest to half, else 1 (ACE Music's rule)."""
    if not 30 <= new_bpm <= 300:
        raise RetimeError("The new tempo must be between 30 and 300 BPM")
    if old_bpm <= 0:
        raise RetimeError("The song has no tempo")
    pace = min((1.0, 0.5, 2.0), key=lambda f: abs(math.log(new_bpm * f / old_bpm)))
    return 1.0 / pace


def _scale_notes(notes: list[Note], factor: float) -> list[Note] | None:
    """The notes with starts and lengths times factor; None when halving would split a 16th."""
    out = []
    for n in notes:
        if factor < 1 and (n.start % 2 or n.dur % 2):
            return None
        out.append(Note(int(n.start * factor), max(1, int(n.dur * factor)), n.pitch, n.vel, n.lyric))
    return out


def _melody(score: SongScore, factor: float) -> list[ScoreNote] | None:
    spb = score.steps_per_bar
    out: list[ScoreNote] = []
    for n in score.melody:
        a, d = n.bar * spb + n.start, n.dur
        if factor < 1 and (a % 2 or d % 2):
            return None
        a, d = int(a * factor), max(1, int(d * factor))
        b, at = divmod(a, spb)
        # A note stretched over the middle of its old bar now meets a bar line: it ends there.
        out.append(ScoreNote(bar=b, start=at, dur=max(1, min(d, spb - at)), pitch=n.pitch, syl=n.syl))
    return out


def _sections(sections: list[Section], factor: float, bars: int) -> list[Section]:
    starts: list[tuple[int, str]] = []
    for s in sorted(sections, key=lambda s: s.start_bar):
        b = min(bars - 1, int(s.start_bar * factor))
        if not starts or b > starts[-1][0]:
            starts.append((b, s.name))
    if not starts or starts[0][0] != 0:
        starts.insert(0, (0, starts[0][1] if starts else "main"))
    return [Section(name=n, start_bar=b, bars=(starts[i + 1][0] if i + 1 < len(starts) else bars) - b) for i, (b, n) in enumerate(starts)]


def _chords(chords: list[str], factor: float, bars: int) -> tuple[list[str], int]:
    """The chord of each new bar, and how many chords were dropped (halving joins two bars)."""
    if factor == 2:
        return [c for c in chords for _ in (0, 1)][:bars], 0
    if factor == 0.5:
        pairs = [chords[i : i + 2] for i in range(0, len(chords), 2)]
        return [p[0] for p in pairs][:bars], sum(1 for p in pairs if len(p) == 2 and p[0] != p[1])
    return list(chords[:bars]), 0


def retime(score: SongScore, parts: list[Part], bpm: float, *, rewrite_parts: bool = True) -> Retimed:
    """The song at bpm, the melody at its nearest pace. See the module's docstring."""
    old = float(score.bpm)
    factor = pace_factor(old, bpm)
    notes: list[str] = []
    new_bpm = float(bpm)
    vocal_parts = [p for p in parts if p.track in VOCAL_TRACKS]
    melody = _melody(score, factor)
    must_scale = parts if not rewrite_parts else vocal_parts
    scaled = {p.name: _scale_notes(p.notes, factor) for p in must_scale}
    if factor != 1 and (melody is None or any(v is None for v in scaled.values())):
        # A note on an odd 16th can't be halved: keep the notes as written and take the
        # tempo nearest to the old pace instead, as ACE Music does with such a score.
        new_bpm = round(bpm / factor, 2)
        notes.append(f"Some notes fall on odd 16ths, so they couldn't be counted anew; the song is at {new_bpm:g} BPM instead, with its notes as written.")
        factor = 1.0
        melody = list(score.melody)
        scaled = {p.name: list(p.notes) for p in must_scale}
    bars = max(1, math.ceil(score.bars * factor))
    chords, dropped = _chords(score.chords, factor, bars)
    if dropped:
        notes.append(f"Halving joined two bars into one {dropped} times where their chords differed; the first chord of each pair was kept.")
    new_score = score.model_copy(
        update={
            "bpm": new_bpm,
            "bars": bars,
            "melody": melody,
            "chords": chords + [chords[-1]] * (bars - len(chords)) if chords else chords,
            "sections": _sections(score.sections, factor, bars) if factor != 1 else list(score.sections),
            "notes": (score.notes + " " if score.notes else "") + f"Retimed from {old:g} to {new_bpm:g} BPM.",
        }
    )
    if factor == 1:
        new_parts = [Part(p.name, p.track, p.program, p.is_drum, list(p.notes), p.prompt) for p in parts]
    elif rewrite_parts:
        backing = [s for s in new_score.stems if s.track not in VOCAL_TRACKS]
        written = {p.name: p for p in arrange(new_score, backing)}
        new_parts = []
        for p in parts:
            if p.name in scaled:
                new_parts.append(Part(p.name, p.track, p.program, p.is_drum, scaled[p.name] or [], p.prompt))
            elif p.name in written:
                new_parts.append(written[p.name])
            else:
                # A part the arranger doesn't know how to write: stretch it when it can be.
                stretched = _scale_notes(p.notes, factor)
                new_parts.append(Part(p.name, p.track, p.program, p.is_drum, stretched if stretched is not None else [], p.prompt))
                if stretched is None:
                    notes.append(f"{p.name} couldn't be halved and the arranger can't write it, so it is empty.")
        notes.append("The drums, bass and chord parts were written again for the new tempo; the melody and chords stayed.")
    else:
        new_parts = [Part(p.name, p.track, p.program, p.is_drum, scaled[p.name] or [], p.prompt) for p in parts]
    out = Retimed(new_score, new_parts, new_bpm, factor, old, notes)
    if factor != 1:
        out.notes.insert(0, f"The melody keeps its pace: its notes are {'twice' if factor == 2 else 'half'} as long at {new_bpm:g} BPM, so it sounds as fast as it did at {old:g}.")
    return out
