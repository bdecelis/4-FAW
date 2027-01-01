"""Lyrics set to the melody, one syllable per note (Milestone 1c).

Milestone 1b gave ACE Music Flash a melody and a set of lyrics that were written
separately: the melody ran through the verse, chorus and outro while the lyrics had
four verse lines, so the model had to squeeze or stretch words onto notes that were
never meant for them. Here the song's form comes from the lyrics instead:

- each lyric line gets its own phrase (two bars by default, longer for long lines),
  with one note per syllable and a beat of rest at the end to breathe;
- each lyric section ([Verse], [Chorus] ...) becomes a section of the song, with an
  instrumental intro and outro around them;
- a line that repeats (a chorus hook) gets the same tune each time.

Syllables come from a small English rule set (vowel groups, a silent final e,
consonants split between syllables). It is not a dictionary, so a few words split
oddly, but the count is close enough to place one note per syllable.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .score import Key, ScoreNote, SongScore, chord_pcs, parse_chord

TAG_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
VOWELS = set("aeiouy")
LEFT_PAIRS = ("ng", "ck", "nk")  # stay with the syllable before: "sing-ing"
DIGRAPHS = ("th", "sh", "ch", "ph", "wh", "gh", "qu")  # start the next syllable: "fa-ther"
ONSETS = ("bl", "br", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "pl", "pr", "tr", "tw", "sc", "sk", "sl", "sm", "sn", "sp", "st", "sw")


@dataclass
class Syllable:
    text: str
    word_end: bool


@dataclass
class LyricLine:
    text: str
    syllables: list[Syllable]


@dataclass
class LyricSection:
    name: str
    lines: list[LyricLine] = field(default_factory=list)


@dataclass
class LinePlacement:
    section: int  # index into the lyric sections
    line: LyricLine
    start_bar: int
    bars: int


# -- syllables ------------------------------------------------------------------------------


def _vowel_groups(w: str) -> list[tuple[int, int]]:
    """(start, end) of each run of vowels; a y that starts the word counts as a consonant."""
    groups: list[tuple[int, int]] = []
    i = 0
    while i < len(w):
        if w[i] in VOWELS and not (w[i] == "y" and i == 0):
            j = i
            while j < len(w) and w[j] in VOWELS:
                j += 1
            groups.append((i, j))
            i = j
        else:
            i += 1
    return groups


def syllabify(word: str) -> list[str]:
    """Split one word into syllables, keeping its spelling and punctuation."""
    letters = [(i, ch) for i, ch in enumerate(word) if ch.isalpha()]
    if not letters:
        return [word] if word else []
    w = "".join(ch.lower() for _, ch in letters)
    groups = _vowel_groups(w)
    if w.startswith("every") and len(groups) >= 3:  # sung "ev-ry"
        groups = [(0, 1), (3, 5)] + groups[3:]
    # A silent final e ("home", "inside"), but not "-le" after a consonant ("little").
    if len(groups) > 1 and w.endswith("e") and groups[-1] == (len(w) - 1, len(w)):
        if not (len(w) >= 3 and w[-2] == "l" and w[-3] not in VOWELS):
            groups.pop()
    # A silent -ed after anything but t or d ("borrowed", "called"), and -es after most letters.
    if len(groups) > 1 and groups[-1][0] == len(w) - 2 and w[-1] in "ds" and w[-2] == "e":
        before = w[-3] if len(w) >= 3 else ""
        if (w[-1] == "d" and before not in "td") or (w[-1] == "s" and before not in "sxzcgh"):
            groups.pop()
    if len(groups) <= 1:
        return [word]
    cuts: list[int] = []
    for (_, end), (nxt, _) in zip(groups[:-1], groups[1:]):
        cons = w[end:nxt]
        if len(cons) <= 1:
            cut = end
        elif cons[:2] in LEFT_PAIRS:
            cut = end + 2
        elif cons in DIGRAPHS or cons in ONSETS:
            cut = end
        else:
            cut = end + 1
        cuts.append(cut)
    # Map letter positions back to the original string (keeps apostrophes and punctuation).
    pos = [i for i, _ in letters]
    parts, last = [], 0
    for c in cuts:
        at = pos[c] if c < len(pos) else len(word)
        parts.append(word[last:at])
        last = at
    parts.append(word[last:])
    return [p for p in parts if p]


def line_syllables(text: str) -> list[Syllable]:
    out: list[Syllable] = []
    for word in text.split():
        sy = syllabify(word)
        if not any(ch.isalnum() for ch in word):
            continue
        for i, s in enumerate(sy):
            out.append(Syllable(s, i == len(sy) - 1))
    return out


def parse_lyrics(text: str) -> list[LyricSection]:
    """Sections from [Tag] lines; text before any tag is a verse. Empty sections are dropped."""
    sections: list[LyricSection] = []
    current: LyricSection | None = None
    for raw in text.splitlines():
        m = TAG_RE.match(raw)
        if m:
            current = LyricSection(m.group(1).strip().lower())
            sections.append(current)
            continue
        line = raw.strip()
        if not line:
            continue
        if current is None:
            current = LyricSection("verse")
            sections.append(current)
        syl = line_syllables(line)
        if syl:
            current.lines.append(LyricLine(line, syl))
    return [s for s in sections if s.lines]


# -- the song's form -------------------------------------------------------------------------


def line_bars(n_syllables: int, steps_per_bar: int, bars_per_line: int = 2) -> int:
    """Bars for one line: room for a note of at least an eighth per syllable plus a beat of rest."""
    need = n_syllables * 2 + 4
    return max(bars_per_line, math.ceil(need / steps_per_bar))


def song_form(
    sections: list[LyricSection],
    *,
    steps_per_bar: int,
    intro_bars: int = 4,
    outro_bars: int = 4,
    bars_per_line: int = 2,
) -> tuple[list[dict[str, Any]], list[LinePlacement]]:
    """The song's sections (intro, the lyric sections, outro) and where each line sits."""
    form: list[dict[str, Any]] = []
    places: list[LinePlacement] = []
    bar = 0
    if intro_bars:
        form.append({"name": "intro", "start_bar": 0, "bars": intro_bars})
        bar = intro_bars
    for si, sec in enumerate(sections):
        start = bar
        for line in sec.lines:
            n = line_bars(len(line.syllables), steps_per_bar, bars_per_line)
            places.append(LinePlacement(si, line, bar, n))
            bar += n
        form.append({"name": sec.name, "start_bar": start, "bars": bar - start})
    if outro_bars:
        form.append({"name": "outro", "start_bar": bar, "bars": outro_bars})
    return form, places


def flash_lyrics(form: list[dict[str, Any]], sections: list[LyricSection]) -> str:
    """Lyrics as Flash reads them: a [Tag] for every section of the song, in order, with
    the lines under the sung ones and nothing under the intro and outro."""
    blocks: list[str] = []
    si = 0
    for f in form:
        name = f["name"]
        tag = "[" + name[:1].upper() + name[1:] + "]"
        if name in ("intro", "outro"):
            blocks.append(tag)
            continue
        lines = sections[si].lines if si < len(sections) else []
        si += 1
        blocks.append("\n".join([tag] + [ln.text for ln in lines]))
    return "\n\n".join(blocks)


# -- setting the words to a tune --------------------------------------------------------------


def _rhythm(syl: list[Syllable], steps: int) -> list[tuple[int, int]]:
    """(start, length) in 16ths within the line for each syllable. Quarter notes when they
    fit, else eighths; spare time lengthens the last syllable, then word endings."""
    n = len(syl)
    usable = steps - 4  # a beat of rest at the end of the line
    base = 4 if n * 4 <= usable else 2
    durs = [base] * n
    slack = usable - n * base
    grow = min(slack, max(0, 8 - base))
    durs[-1] += grow
    slack -= grow
    for i in range(n - 1):
        if slack < base:
            break
        if syl[i].word_end:
            durs[i] += base
            slack -= base
    lead = slack - slack % base  # whatever is left starts the line a little later
    out, pos = [], lead
    for d in durs:
        out.append((pos, d))
        pos += d
    return out


def _register(section_name: str) -> tuple[int, int]:
    n = section_name.lower()
    if "chorus" in n or "hook" in n:
        return 60, 74
    if "bridge" in n:
        return 59, 72
    return 55, 69


def set_melody(score: SongScore, places: list[LinePlacement], sections: list[LyricSection], seed: int = 0) -> list[ScoreNote]:
    """One note per syllable, on the score's chords. Lines with the same words get the same tune."""
    key = Key(score.key)
    scale = set(key.scale)
    spb = score.steps_per_bar
    rng = np.random.default_rng(seed)
    melody: list[ScoreNote] = []
    tunes: dict[str, list[int]] = {}
    prev = 60 + key.root if 60 + key.root <= 67 else 48 + key.root
    for pl in places:
        lo, hi = _register(sections[pl.section].name)
        rhythm = _rhythm(pl.line.syllables, pl.bars * spb)
        norm = re.sub(r"[^a-z' ]", "", pl.line.text.lower()).strip()
        reuse = tunes.get(norm)
        pitches: list[int] = []
        for i, ((pos, dur), sy) in enumerate(zip(rhythm, pl.line.syllables)):
            bar = pl.start_bar + pos // spb
            at = pos % spb
            dur = min(dur, spb - at)  # notes stop at the bar line
            if reuse is not None and i < len(reuse):
                pitch = reuse[i]
            else:
                chord = score.chords[min(bar, len(score.chords) - 1)]
                root_pc, iv = parse_chord(chord)
                tones = set(chord_pcs(chord))
                if len(iv) == 2:  # power chord: sing the key's third over it
                    tones |= {p for p in scale if (p - root_pc) % 12 in (3, 4)}
                last = i == len(rhythm) - 1
                on_beat = at % 4 == 0
                pool = tones if (on_beat or last) else scale
                cands = [m for m in range(lo, hi + 1) if m % 12 in pool]
                if last:
                    firm = [m for m in cands if (m - root_pc) % 12 in (0, 3, 4)]
                    cands = firm or cands
                # Rise through the first half of the line, fall through the second.
                up = i < len(rhythm) / 2
                limit = 7 if (on_beat or last) else 4
                near = [m for m in cands if abs(m - prev) <= limit] or cands
                ahead = [m for m in near if (m > prev if up else m < prev)] or near
                # Steps and small leaps; a repeated note only now and then.
                ahead.sort(key=lambda m: (abs(m - prev) if m != prev else 3.5, m))
                pitch = ahead[min(len(ahead) - 1, int(rng.integers(0, 3)))]
            melody.append(ScoreNote(bar=bar, start=at, dur=max(1, dur), pitch=pitch, syl=sy.text + ("" if sy.word_end else "-")))
            pitches.append(pitch)
            prev = pitch
        tunes.setdefault(norm, pitches)
    return melody


def apply_lyrics(score: SongScore, lyrics: str, *, seed: int = 0, bars_per_line: int = 2, intro_bars: int = 4, outro_bars: int = 4) -> tuple[SongScore, list[LyricSection]]:
    """A copy of the score whose form comes from the lyrics and whose melody sings them.
    The score's chords are kept, repeated or trimmed to fit the new form section by section."""
    sections = parse_lyrics(lyrics)
    if not sections:
        return score, []
    form, places = song_form(
        sections, steps_per_bar=score.steps_per_bar, intro_bars=intro_bars, outro_bars=outro_bars, bars_per_line=bars_per_line
    )
    from .planner import Section

    total = sum(f["bars"] for f in form)
    new = score.model_copy(
        update={
            "bars": total,
            "sections": [Section(**f) for f in form],
            "chords": _fit_chords(score, form),
            "lyrics": flash_lyrics(form, sections),
        }
    )
    new = new.model_copy(update={"melody": set_melody(new, places, sections, seed)})
    return new, sections


def _fit_chords(score: SongScore, form: list[dict[str, Any]]) -> list[str]:
    """For each new section, reuse the chords of the old section of the same kind (verse,
    chorus ...), looping them; fall back to the whole old progression."""
    by_kind: dict[str, list[str]] = {}
    for s in score.sections:
        kind = _kind(s.name)
        by_kind.setdefault(kind, score.chords[s.start_bar : s.start_bar + s.bars])
    out: list[str] = []
    for f in form:
        src = by_kind.get(_kind(f["name"])) or score.chords or ["C"]
        out += [src[i % len(src)] for i in range(f["bars"])]
    return out


def _kind(name: str) -> str:
    n = name.lower()
    for k in ("intro", "verse", "chorus", "bridge", "outro"):
        if k in n:
            return k
    return "verse"


# -- lyrics in the score ------------------------------------------------------------------


def abc_lyric_lines(melody: list[ScoreNote], bars: int, bars_per_line: int = 4) -> list[str]:
    """ABC w: lines, one per music line of bars_per_line bars ('' where a line is not sung).
    A syllable that carries on into the next ends in '-', as in ABC and MIDI lyrics."""
    notes = sorted((n for n in melody if n.syl), key=lambda n: (n.bar, n.start))
    lines: list[str] = []
    for first in range(0, bars, bars_per_line):
        text = ""
        for n in notes:
            if first <= n.bar < first + bars_per_line:
                if text and not text.endswith("-"):
                    text += " "
                text += _abc_safe(n.syl)
        lines.append(text)
    return lines


def _abc_safe(text: str) -> str:
    # In w: lines '-' splits syllables, '_' holds, '*' skips and '~' joins words; drop the rest.
    return re.sub(r"[\\*_~|%]", "", text)


# What Flash gets as lyrics for a song that nobody sings (ACE Music's own word for it).
INSTRUMENTAL_LYRICS = "[Instrumental]"
# Added to the description of such a song, so it doesn't ask for a voice either.
INSTRUMENTAL_CAPTION = "Instrumental, no vocals: a lead instrument plays the melody."
# The melody voice's name when an instrument plays it. ACE Music 0.4.4 names it this way for
# its instrumental covers, because a voice still named like a vocal is often sung anyway,
# whatever the lyrics say (ACE Music issue #302).
INSTRUMENT_MELODY_VOICE = 'V:Ins2 name="Ins2 Melody"'


def is_sung(score: SongScore) -> bool:
    """Whether any note of the melody carries a syllable."""
    return any(n.syl for n in score.melody)


def lyrics_for_flash(score: SongScore, instrumental: bool | None = None) -> str:
    """The lyrics to send with flash_score_abc's score: the song's own, or the instrumental
    marker when nobody sings (instrumental None: decide from the melody's syllables)."""
    sung = is_sung(score) if instrumental is None else not instrumental
    return score.lyrics if sung and score.lyrics.strip() else INSTRUMENTAL_LYRICS


def flash_score_abc(score: SongScore, title: str = "", *, lyric_lines: bool = False, instrumental: bool | None = None) -> str:
    """The song in the layout ACE Music Flash writes and reads: a Vocal voice (the melody,
    with chord names) and an Instrument voice (the bass root of each bar's chord).
    lyric_lines adds ABC w: lines under the vocal; Flash's own scores have none, so this
    is an option to test, not the default.

    instrumental gives the melody to an instrument: the voice is named like one and no
    w: lines are written. None (the default) does this when no note of the melody carries
    a syllable, so a song without lyrics isn't sung anyway."""
    from .score import abc_header, abc_voice

    if instrumental is None:
        instrumental = not is_sung(score)
    key = score.key_obj()
    spb = score.steps_per_bar
    vocal = [(n.bar * spb + n.start, n.dur, [n.pitch]) for n in score.melody]
    bass = []
    for b, sym in enumerate(score.chords[: score.bars]):
        root, _ = parse_chord(sym)
        bass.append((b * spb, spb, [41 + (root - 41) % 12]))
    vbody = abc_voice(vocal, key=key, bars=score.bars, steps_per_bar=spb, chords=score.chords)
    if lyric_lines and not instrumental:
        words = abc_lyric_lines(score.melody, score.bars)
        lines = []
        for i, music in enumerate(vbody.split("\n")):
            lines.append(music)
            if i < len(words) and words[i]:
                lines.append("w: " + words[i])
        vbody = "\n".join(lines)
    ibody = abc_voice(bass, key=key, bars=score.bars, steps_per_bar=spb)
    head = abc_header(score, title or score.caption[:60] or "Untitled")
    k_line = head.pop()  # K: goes after the voice list
    melody_voice, melody_id = (INSTRUMENT_MELODY_VOICE, "V:Ins2") if instrumental else ('V:1 name="Vocal"', "V:1")
    return "\n".join(
        head
        + ["% Sections: " + ", ".join(f"{s.name} (bars {s.start_bar + 1}-{s.start_bar + s.bars})" for s in score.sections)]
        + [melody_voice, 'V:2 name="Instrument" clef=bass', k_line, melody_id, vbody, "V:2", ibody]
    ) + "\n"
