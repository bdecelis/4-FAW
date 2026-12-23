# Milestone 1c: a MIDI-first song, stems carved out

Milestone 1b brought the stems much tighter onto the beat, but the vocal was garbled, synth bled into it, and the songs still didn't sound great. Milestone 1c keeps the score-first idea and makes one MIDI file the master for the whole song. It answers three questions:

1. **Vocals:** with one syllable written under each melody note, and the vocal split out of Flash's song by a dedicated separator, are the words clear?
2. **Bleed:** does muting every stem wherever its MIDI part is silent remove the bleed without cutting into real notes?
3. **Tightness:** does nudging each stem onto its MIDI part's note starts keep the stems together when they play at once?

Milestone 1c is done when listening picks a vocal source and a default way to build the instrument stems.

## Why the Milestone 1b vocal was garbled

Reading the Milestone 1b code (an inference, not a measurement): the default lyrics had one four-line verse, but the melody ran for twelve bars through the verse, chorus and outro, and it was written without looking at the lyrics. Flash had to stretch four lines over three sections and a melody that didn't match their syllables. The vocal was also taken out of Flash's song with ACE-Step's extract task, which is built to make a stem rather than separate one, so it can carry other instruments with it.

## What changed

1. **The MIDI master.** Every part goes into one multi-track MIDI file (`score/song.mid`) on one tempo and bar grid. It also holds the key signature, a marker at the start of each section, each part's sound prompt, and the lyrics, one syllable per vocal note as MIDI lyric events. Every score Flash reads, and every guide render, is made from this file. You can open it in any DAW, change notes, lyrics or sections, and run the test again from your edited file with `--midi`.
2. **Sung lyrics.** The song's form now comes from the lyrics: each lyric line gets two bars (more if it has many syllables), with room to breathe between lines, plus a four-bar intro and outro. The melody is written to the syllables: one note per syllable, chord tones on the strong beats and at the ends of lines, rising through the first half of a line and falling at the end, and each section in its own range (the chorus sits higher). A line that repeats gets the same tune. Flash gets the lyrics with one tag per section and a two-voice score (`V:1` vocal, `V:2` the chord roots). With `--lyric-lines`, the syllables are also written under the vocal notes as ABC `w:` lines, to test whether Flash follows them more closely.
3. **A cleaner vocal stem.** The vocal now comes out of Flash's song through a vocal separator, Mel-Band RoFormer, run by [audio.cpp](https://github.com/0xShug0/audio.cpp). ACE-Step's extract still runs for comparison (turn it off with `--no-extract-vocal`). The rest of the song, minus the vocal, is the instrumental the instruments are cut from: by HTDemucs or DeFormer if you set one up (experimental projects only, see Licences), otherwise by ACE-Step's extract.
4. **Muting by the MIDI.** Each stem is muted wherever its MIDI part is silent for more than 0.3 seconds, with short fades so nothing clicks. This trims bleed in every stem, the vocal included. Both versions are saved, so you can hear what the muting took away.
5. **The timing check.** Each stem's note starts are compared with its MIDI part. If the whole stem sits early or late, it is moved; then each section is checked on its own and moved by up to 80 ms where it drifts, with crossfades at the joins. Moves under 6 ms are left alone. Flash's full song is also moved onto the grid before anything is cut from it.

The two methods:

- **Flash song from the MIDI master:** Flash renders the whole song with lyrics. The vocal is separated out, the instruments are cut from the rest, and every stem is moved onto the grid and muted where its part is silent.
- **Guide stems with cover, plus the Flash vocal:** each instrument's guide render from the MIDI goes through ACE-Step's cover task (strength 0.7 by default), is moved onto the grid and muted where its part is silent. The separated Flash vocal is added on top.

## Set up the vocal separator (on your PC)

Milestone 1c runs without it, but then the vocal comes from ACE-Step's extract, as in Milestone 1b. These installs are yours to do.

1. **audio.cpp.** Download the Windows x64 package for your GPU from the [audio.cpp releases page](https://github.com/0xShug0/audio.cpp/releases) (CUDA for an NVIDIA card; Vulkan also works). The CUDA packages ship the CUDA runtime in a separate `cudart` archive: extract it into the same folder as the programs. Note where `audiocpp_cli.exe` is.
2. **Mel-Band RoFormer.** Download the Mel-Band RoFormer GGUF file from the [audio.cpp GGUF repository](https://huggingface.co/audio-cpp/audio.cpp-gguf), in its `Mel-Band-RoFormer-GGUF` folder (the `q8_0` file is a good start). audio.cpp's WebUI and model manager can also download it.
3. **Tell 4-FAW where they are:**

```powershell
# Windows PowerShell
$env:FAW_AUDIOCPP_CLI="C:\audiocpp\audiocpp_cli.exe"
$env:FAW_VOCAL_SEPARATOR_MODEL="C:\audiocpp\models\mel-band-roformer-q8_0.gguf"
faw check --separator
```

`faw check --separator` checks that 4-FAW can find audio.cpp's program and the model file. `faw separate song.wav --out separated` splits any song into vocals and the rest, which is a quick way to hear the separator on its own.

**Optional: HTDemucs** for cutting the instruments (drums, bass and other; the six-stem version adds guitar and piano). Get its package the same way, then set `FAW_STEM_SEPARATOR_MODEL` to its folder or `.gguf` file. Its weights' licence is unclear (see Licences), so only experimental projects use it: run with `--mode experimental`. `faw separate song.wav --stems` tries it on its own.

| Variable | Default | Meaning |
|---|---|---|
| `FAW_AUDIOCPP_CLI` | empty | Path of `audiocpp_cli`; empty looks for it on the PATH |
| `FAW_AUDIOCPP_BACKEND` | `best` | `cuda`, `vulkan`, `cpu`, `metal` or `best` |
| `FAW_AUDIOCPP_ARGS` | empty | Extra arguments for audio.cpp, e.g. `--session-option mel_band_roformer.num_overlap=4` |
| `FAW_VOCAL_SEPARATOR_MODEL` | empty | Mel-Band RoFormer model file or folder; empty means no vocal separator |
| `FAW_VOCAL_SEPARATOR_FAMILY` | `mel_band_roformer` | audio.cpp family, only needed for a model folder |
| `FAW_STEM_SEPARATOR_MODEL` | empty | HTDemucs model file or folder (optional) |
| `FAW_STEM_SEPARATOR_FAMILY` | `htdemucs` | `htdemucs`, `htdemucs_6stems`, or `deformer` (see below) |

**Optional and experimental: DeFormer** cuts the instrumental into 12 stems (drums, bass, vocals, piano, acoustic and electric guitar, wind, pitched percussion, keys, sitar, effects and strings), which matches the parts of a song better than HTDemucs's four or six. Guitar gets the electric and acoustic guitar stems together, synth gets keys, and so on. DeFormer runs in a Python environment of its own; [getting-started-windows.md](getting-started-windows.md#6-deformer-optional-experimental-non-commercial) lists every step, including accepting its Hugging Face access form. Its code and checkpoints are CC BY-NC 4.0, non-commercial, so it runs only in experimental projects, and the report says when a run's stems came from it:

```powershell
faw m1c --mode experimental --stem-separator deformer
faw separate song.wav --stems --stem-separator deformer --out separated
```

## Run it

Flash and ACE-Step need to be set up as for Milestone 1b, and ACE-Step's API server must be running before you start. `Start-4FAW.cmd` or `faw start` starts it for you; see [getting-started-windows.md](getting-started-windows.md). ACE-Step cuts the instruments out of Flash's song, makes the comparison vocal, and restyles the guide stems. `faw m1c` checks that it can reach ACE-Step (and the Flash service, if that's the engine in use) before it starts, and stops with a message saying how to start it if it can't.

If ACE-Step fails after Flash has rendered, the parts done so far go into the report and Flash's song stays in the run folder. `--reuse <run folder>` runs again from that folder's MIDI master and Flash song, without rendering Flash again:

```powershell
faw m1c --reuse data\experiments\m1c-20261219-050912
```

```powershell
$env:FAW_BACKEND="real"
faw m1c --release-flash
```

```bash
faw m1c --lyrics-file my-lyrics.txt --key "E minor" --bpm 96
faw m1c --lyric-lines                                   # also write the syllables under the notes for Flash
faw m1c --methods flash_song --no-extract-vocal         # only the Flash method, separator vocal only
faw m1c --midi data/experiments/m1c-.../score/song.mid  # rerun from a MIDI master you edited
```

A lyrics file is plain UTF-8 text with section tags on their own lines (`[Verse]`, `[Chorus]`, `[Bridge]`); text before the first tag counts as a verse. The default lyrics are the Milestone 1b verse plus a chorus.

When you edit `song.mid` in a DAW, keep one track per part, named as it was (drums, bass, guitar, synth, vocals), and keep the vocal's lyric events on its notes if you want Flash to sing them. Markers become sections; without them the whole song is one section. The key comes from the key signature, or is estimated from the notes if there is none.

Other options: `--no-lock` and `--no-gate` turn off the timing check and the muting, `--strengths 0.5,0.7` tries more cover strengths, `--seed` changes the take, and `--mode experimental` allows models whose licence is unclear.

## Where the results go

```
data/experiments/m1c-<date>-<time>/
  report.md               Summary tables and how to read them
  results.json            Every number in the report
  listening-sheet.csv     One row per file to listen to, with columns to fill in
  score/song.mid          The MIDI master: every part, the lyrics, the sections
  score/song.abc          The score Flash read
  score/lyrics.txt        The lyrics Flash read
  score/part-*.abc        Each pitched part as ABC
  guides/                 The plain render of each part from the MIDI, and all of them mixed
  flash_song/
    00-flash-full-mix.wav          Flash's song as rendered
    01-flash-full-mix-on-grid.wav  The same, moved onto the MIDI grid
    02-instrumental.wav            The song minus the separated vocal
    10-vocals-separated.wav        The vocal from the separator; 11- is the same muted by the MIDI
    12-vocals-extract.wav          The vocal from ACE-Step's extract, for comparison; 13- muted
    2N-<stem>.wav                  Each instrument as cut; 2N-<stem>-clean.wav moved and muted
    98-stems-raw-mix.wav           The stems as cut, mixed
    99-stems-mixed.wav             The clean stems mixed
  guide_cover_70/
    0N-<stem>.wav, -clean.wav      Each restyled instrument, then moved and muted
    97-instruments-only.wav        The clean instruments mixed
    99-stems-mixed.wav             The same with the Flash vocal on top
```

## The new numbers

- **Syllables on time:** the vocal's note starts against the written syllable starts, within 80 ms. Higher means the words land on their notes.
- **Timing before → after:** the median distance from each written note start to the nearest note start heard in the stem, before and after the timing check. Lower is tighter.
- **Leak in gaps before → after:** how loud a stem is where its part is silent, against where it plays. −40 dB or lower is clean; near 0 means something else fills the gaps. It shows n/a when the part has no gaps longer than half a second.
- **Shift:** how far the timing check moved each section, in ms.

Key rank, margin, bleed vs guide and drum hits read as in [Milestone 1b](milestone-1b.md).

## Decide

Listen first; the numbers only point your ears at problems.

1. **Vocal:** separated or extracted, and does muting by the MIDI help or cut words off? Did `--lyric-lines` make the words clearer?
2. **Instruments:** cut from Flash's song, or the guide stems restyled by cover?
3. **Clean-up:** keep the timing check and the muting on by default?

Fill in `listening-sheet.csv` with your picks and notes.

## Chord check (option)

With `--chord-check` (or `FAW_CHORD_CHECK=1` in `faw.env`), the report adds a "Chord check" table: for the guides, Flash's song, its instrumental, every cleaned pitched stem and each method's mix, how often the chord heard in a bar is the score's chord for that bar. It reads each bar's pitch content and picks the closest major or minor chord, leaning towards chords in the song's key when a bar is unclear. It needs no model and adds a few seconds.

- **Chord:** same root, and same major or minor where the score's chord has a third. Power chords such as `C5` match on their root.
- **Root:** same root, whatever the quality. For a bass stem this is the column to trust, since one bass note reads as a chord on that note.
- **Fits:** the heard chord shares two notes with the written one, which forgives a related chord.
- **Start with the guides row.** The guides play the score exactly, so anything below 1.0 there is the chord reader's own error on this song.
- Under the table, Flash's song is listed bar by bar as written→heard, so you can see where it wanders.

To check files from an earlier run without rendering again:

```powershell
faw chords data\experiments\m1c-<date>-<time>\flash_song\00-flash-full-mix.wav --score data\experiments\m1c-<date>-<time> --bars
```

## First-beat alignment (option)

Every run now measures where Flash's beat sits against the score, searching up to 2 seconds either way, and the report gives that offset with how sure it is. The timing lock that follows only moves the song by up to 80 ms, so a render that starts half a second late was never fixed before.

With `--align-first-beat` (or `FAW_ALIGN_FIRST_BEAT=1`), the song is moved by that offset before the vocal is separated and the timing lock runs, but only when:

- the offset is larger than the timing lock's 80 ms, and
- it is sure: music repeats every beat, so a shift by one whole beat can score almost as well as the right one. The offset counts as sure when it clearly beats a one-beat shift, or when it beats it and also agrees with the gap between the first sound in the render and the first written note.

When it moves the song, it saves `flash_song/01-flash-full-mix-first-beat.wav`. `--first-beat-max SECONDS` (or `FAW_FIRST_BEAT_MAX_S`) widens or narrows the search. To try it on a render you already have, run `faw m1c --reuse <run folder> --align-first-beat --chord-check`.

## Render check (dettato, experimental)

With `--render-check` (and `--mode experimental`), dettato transcribes the renders back to MIDI after the methods have run, and the report adds a "Render check" table: for every guide render, Flash's song and every cleaned stem, how many of the written notes it played with the right pitch and within 50 ms, the same allowing any octave, the drum hits, and the median timing offset. Setup is in [getting-started-windows.md](getting-started-windows.md#7-dettato-the-render-check-optional-experimental).

How to read it:

- **Start with the guide rows.** The guides play the MIDI master exactly, so whatever they lose is dettato's own error. A Flash or ACE-Step row is only worse than the score by the gap to its guide row.
- **Pitched notes are pooled.** dettato names instruments roughly (its author reports a quarter of a jazz saxophone's notes landing in the piano track), so the check compares pitches and times and ignores which track a note landed in. A stem that picks up another instrument's notes shows as extra heard notes.
- **Any octave** forgives octave mistakes, which transcribers often make on bass and distorted guitar.
- **Performance MIDI:** dettato keeps the recording's timing instead of snapping to a beat, which is what makes the offset column meaningful.
- **Limits:** pitched notes only on the 88 piano keys; drums only from audio recorded at 40 kHz or more (4-FAW's renders are 48 kHz). dettato's benchmark figures are its author's own.

## Licences

- **Mel-Band RoFormer:** MIT, as listed in audio.cpp's model licence table (checked 18 Dec 2026), not read from the model's own card. Confirm it before any shared or paid use. audio.cpp itself is Apache 2.0.
- **HTDemucs:** the code is MIT, but the registry keeps the weights as unclear, so commercial projects skip it and ACE-Step cuts every instrument instead.
- **dettato:** code and weights Apache-2.0 (its repository and model cards, checked 22 Dec 2026), which allows commercial use. The model cards also list training data: the grouper used MUSDB18 and IRMAS and the drum model used MUSDB18-HQ, which carry non-commercial or research-only terms. 4-FAW uses dettato only to measure renders; its MIDI never goes into the audio, so it doesn't change what you can do with the music. As asked, the registry still keeps it to experimental projects, and the report marks the check as experimental. This is a reading of the licences, not legal advice.
- **DeFormer:** CC BY-NC 4.0 for its code and checkpoints (its repository's README and its Hugging Face page, checked 19 Dec 2026). Non-commercial means not primarily intended for commercial advantage or money, and the licence says nothing separate about what the model makes, so treat music made with its stems as not for sale. Only experimental projects can use it. This is a reading of the licence, not legal advice.
- **ACE Music V1 Flash:** unchanged from Milestone 1b. Its Community License asks for a separate written licence for an app whose main purpose is making music; see [flash-engine.md](flash-engine.md).
