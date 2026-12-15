# Milestone 1b: score-first stems

Milestone 1 showed that the full-mix fallback keeps the best song structure, while stems made one at a time repeat themselves, feel very syncopated and drift into different keys. Milestone 1b tests whether writing the song down first, as a score, fixes that. It answers three questions:

1. **Instruments:** do stems built from a score (a plain guide render of each part, restyled by ACE-Step's cover task) stay in one key and on one grid, and sound good enough to beat the fallback?
2. **Vocals:** does ACE Music V1 Flash, rendering the whole song from the score with lyrics, give clearer vocals than ACE-Step?
3. **Route A:** can Flash render a single instrument from that instrument's own score, or does it always make a full song?

Milestone 1b is done when listening picks the default method for instruments and for vocals.

## What the test runner does

`faw m1b` takes one song description and:

1. **Writes the score.** The local language model writes a lead sheet as JSON: key, tempo, sections, one chord per bar, a melody (notes and lengths per bar) and the stems. A theory check rejects chords or melody notes outside the key, bars that don't add up, overlapping notes and melody outside a singable range, and sends the problems back to the model to fix, up to three times. If it still fails, a rule-based score is used and the report says so. With `FAW_BACKEND=mock` the rule-based score is always used.
2. **Arranges the parts.** A rule arranger turns the lead sheet into one part per stem: drum patterns per section, bass on chord roots, guitar power chords or strums, held chords for pads and keys, and the melody for the vocal. Heavy styles (metal, rock, punk and similar) get eighth-note power chords and a double kick in the chorus. Every part is saved as MIDI and as ABC, and rendered plainly as a guide (FluidSynth with your SoundFont if set up, otherwise a built-in synth).
3. **Builds the stems four ways**, each in its own project:
   - **Flash song, stems extracted:** Flash renders the whole song from the score, with lyrics. ACE-Step then extracts each stem, the vocal included.
   - **Route A check:** the bass part alone goes to Flash as ABC, with a caption asking for solo bass. Listen for whether other instruments come back.
   - **Control:** the Milestone 1 fallback (ACE-Step full mix, extract, cover at 0.8), with the score's key, tempo and sections.
   - **Guide stems with cover:** each instrument's guide render goes through ACE-Step's cover task, at strengths 0.5, 0.7 and 0.9. Lower strength changes more; higher keeps more of the guide's notes and timing.
4. **Measures every stem** against the score and writes a report.

Flash methods run first. With `--release-flash`, the runner then asks the Flash service to shut down so its GPU memory is free for ACE-Step.

Flash can come from the ACE Music app or service, or from 4-FAW's built-in engine (no app needed, see [flash-engine.md](flash-engine.md)). The built-in engine frees the GPU after each render, so `--release-flash` isn't needed with it.

All methods use fixed seeds (default 1234), so a run can be repeated exactly.

## Where the results go

```
data/experiments/m1b-<date>-<time>/
  report.md               Summary tables and how to read them
  results.json            Every number in the report
  listening-sheet.csv     One row per file to listen to, with columns to fill in
  score/song.abc          The lead sheet (open it in any ABC viewer)
  score/song.json         The same score as data
  score/check.json        Theory check results and the language model's tries
  score/parts.mid         Every arranged part, one MIDI track each
  score/part-*.abc        Each pitched part as ABC
  guides/                 The plain guide render of each part, and all of them mixed
  flash_song/             Flash's full mix, the extracted stems, and the score Flash says it followed
  flash_part/             The bass part's ABC and Flash's render of it
  control/                The fallback's full mix and stems
  guide_cover_50/ _70/ _90/   The restyled stems at each strength
```

Each method's folder also holds `99-stems-mixed.wav`, its instrument stems mixed. The projects appear in the app's project list, named "M1b ...".

## The numbers

- **Stems in key / key rank:** for each pitched stem, how the score's key ranks against the other 11 keys of the same kind by how much of the stem's sound falls on their notes. Rank 1 means no other key fits better. This is the check for the drift heard in Milestone 1.
- **Key fit:** the share of a stem's pitched sound on the key's notes. Random notes score about 0.58. Overtones pull single instruments down, so compare methods with each other.
- **Follows its part (margin):** how much better the stem matches its written part than the same part moved by a tritone. Above about 0.1 the stem follows the notes; near 0 it doesn't.
- **Note F1:** only if Basic Pitch is installed. The share of written notes heard at the right time and pitch.
- **Drums on the written hits (F1):** the drum stem's hits against the written drum part, within 50 ms.
- **Bleed vs guide:** the share of a restyled stem's sound in frequency bands where its guide is silent. A high value suggests cover added other instruments.
- **Stems on tempo:** the tempo estimate counts as right at the score's tempo, half or double. Sustained parts have too few hits for an estimate.

The numbers point your ears at problems. The method is picked by listening.

## Deciding

Fill in `listening-sheet.csv` (same key as the rest, groove straight or syncopated, sound quality 1 to 5, bleed heard, vocal words clear), then decide:

- **Default instrument method:** control, Flash song with extraction, or guide stems with cover (and at which strength).
- **Default vocal route:** Flash's vocal (from the Flash song) or the ACE-Step routes from Milestone 1.
- **Route A:** whether single-part scores to Flash are worth pursuing.

## Licence note

ACE Music V1 Flash's weights are under the ACE Music v1 Flash Community License. Personal and experimental use is fine. An app or service whose main purpose is making music needs a separate written licence from ACE Music, and products using it must credit ACE Music. The registry entry `ace-music-v1-flash` records these as conditions; the summary comes from a third-party write-up, so read the licence itself before any shared or paid use. Everything else Milestone 1b uses is MIT, Apache 2.0 or LGPL (FluidSynth). Check your SoundFont's own licence.
