# Milestone 1: first stems

Milestone 1 answers two questions before the rest of Phase 1 is built on them:

1. **Instruments:** is it better to build a song one stem at a time (each stem listening to the ones before it), or to generate a full mix and then split and remake it?
2. **Vocals:** does ACE-Step's vocals layer follow lyrics? If not, which other route gives usable sung vocals?

Milestone 1 is done when these tests pick the default method for instruments and for vocals.

## What the test runner does

`faw m1` (or the Milestone 1 tests panel in the UI) takes one song description and:

1. **Plans the arrangement** with the local language model: the stems, the order to make them, a prompt for each, and which earlier stems each one listens to. Vocals are left out of the instrument comparison.
2. **Builds the instruments three ways**, each in its own project so you can open it in the app and play it:
   - **Layered, seed A:** the first stem is made by ACE-Step's lego task over silence; every later stem by lego, listening to a mix of the stems it depends on.
   - **Layered, seed B:** the same, but the first stem comes from an instrument-only text prompt. The plan names Stable Audio 3 for this; until its adapter exists, ACE-Step's text-to-music stands in.
   - **Fallback:** ACE-Step generates the full mix, extracts each stem, then remakes each extracted stem with the cover task at strength 0.8, so it keeps the part but loses traces of the other instruments.
3. **Tests the vocals** over the layered backing, in a fourth project:
   - Four lego vocal takes with the same seed: lyrics A, lyrics A again, lyrics B, and no lyrics. If changing the words changes the vocal far more than re-running it does, the layer is reading the lyrics.
   - **Route 1:** a cover of the backing with lyrics A (a sung version of the song), then extract only the vocal.
4. **Measures every stem** and writes a report.

All tests use fixed seeds (default 1234), so a run can be repeated exactly.

## Where the results go

```
data/experiments/m1-<date>-<time>/
  report.md               Summary tables and readings
  results.json            Every number, for comparing runs
  listening-sheet.csv     One row per file, for your ratings
  layered_lego/           01-drums.wav, 02-bass.wav ... 99-stems-mixed.wav
  layered_text/
  fallback/               00-generated-full-mix.wav, each stem's -extracted.wav and remade .wav
  vocals/                 00-backing.wav, 01..04 lego vocal takes, 05-06 route 1, lyrics.txt
```

The projects appear in the app's project list as "M1 ...".

## What the numbers mean

They point your ears at problems; they do not pick the method.

| Column | What it checks | Good sign |
|---|---|---|
| On grid % | Share of note onsets within 25 ms of a 16th-note grid line | High for rhythmic parts (drums, bass); pads have few onsets |
| Tempo est. | Tempo read from the stem's onsets ("n/a" when there are too few) | The project tempo, or half or double it |
| Context sim. | How closely the stem's sound over time matches the mix it listened to | Low to moderate. Very high (above about 0.8) suggests the stem copied its context, which you would hear as bleed |
| Silent % | Share of 50 ms frames below -50 dBFS | Low, unless the part is meant to be sparse |
| Lyrics effect ratio | Difference between lyrics A and B, divided by the difference between two runs with the same lyrics | 3 or more suggests the lyrics are read |

The report also gives an "objective lean" from the numbers alone. Treat it as a tie-breaker.

## How to judge

1. Open `listening-sheet.csv` in a spreadsheet.
2. For each method, play `99-stems-mixed.wav`, then solo each stem (in the app, or the WAV files). Rate how well it fits the groove and how good it sounds, and note any bleed (other instruments faintly audible in a soloed stem).
3. For the vocals, listen to the four lego takes with `lyrics.txt` beside you. Write down the words you hear. Then do the same for route 1.
4. Record the decisions:
   - **Instruments:** layered with seed A, layered with seed B, or fallback.
   - **Vocals:** the lego vocals layer, route 1, or YuE in experimental projects only.

Running two or three different descriptions (for example a beat-led track and a slow harmonic one) gives a fairer picture than one.

## Useful options

```bash
faw m1 --description "slow cinematic piano and strings" --bars 16 --key "D minor" --bpm 70
faw m1 --methods layered_lego,fallback      # skip a method
faw m1 --no-vocals                          # instruments only
faw m1 --seed 99                            # another set of seeds
faw m1 --mode experimental                  # run in an experimental project
```

## Known limits

- The ACE-Step documentation does not say whether the lego task takes lyrics for vocals; that is what this test finds out.
- ACE-Step generates at least 10 seconds. Songs shorter than that are generated at 10 seconds and trimmed.
- The ACE-Step adapter uses the instruction wording from ACE-Step's own `TASK_INSTRUCTIONS` (for example "Generate the bass track based on the audio context:"). If results look off, check that `faw check` shows the base model loaded.
