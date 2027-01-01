# The flow editor

The flow editor shows the song pipeline as steps you can rewire, swap models in and tune, in the browser. It is built on [React Flow](https://reactflow.dev) (`@xyflow/react`, MIT licence).

Open it with **Flow editor** at the top of the app. Flows belong to the open project, so make or open a project first.

## Steps and wires

Each step has inputs on its left and outputs on its right. A wire carries one kind of thing, and only matching ports connect:

| Colour | Kind | What it is |
|---|---|---|
| purple | Lyrics | Lyric text with `[Verse]` / `[Chorus]` tags |
| yellow | MIDI master | Every part, the melody with its lyrics and the sections, on one tempo grid |
| blue | Mix | One piece of audio the length of the song: a full mix or an instrumental |
| green | Stem | One stem, such as the vocal |
| teal | Stems | A set of named stems, one per part |

The steps:

| Step | Takes | Gives | Models |
|---|---|---|---|
| Lyrics | | Lyrics | |
| Write the song (MIDI master) | Lyrics (optional) | MIDI master | gpt-oss-20b, Devstral 24B or the rule-based planner |
| Change the tempo | MIDI master | MIDI master | built-in |
| Render guides | MIDI master | Stems | FluidSynth (the built-in synth if FluidSynth isn't set up) |
| Flash song | MIDI master | Mix | ACE Music V1 Flash |
| Separate the vocal | Mix, MIDI master (optional) | Stem (vocal), Mix (instrumental) | Mel-Band RoFormer, Stem Fission v1-Large or v1-Small, DeFormer, ACE-Step extract |
| Carve out instruments | Mix, MIDI master | Stems | ACE-Step extract, Stem Fission v1-Large or v1-Small, HTDemucs, DeFormer |
| Remove the vocal's reverb | Stem (vocal) | Stem (dry vocal), Stem (reverb) | Stem Fission de-reverb |
| ACE-Step cover per stem | Stems, MIDI master | Stems | ACE-Step 1.5 base or turbo |
| Timing clean-up | MIDI master, Stems and/or a vocal | Stems, vocal | built-in |
| Mix | Stems and/or a vocal | Mix | built-in |

### From ACE Music 0.4.4

- **Instrumental** (on the Flash song step): nobody sings. An instrument plays the melody, the lyrics are left out and the description says it's an instrumental. A song without lyrics always renders this way now, because Flash often sang a melody voice named "Vocal" even with no words (ACE Music found the same and names the voice like an instrument for its instrumental covers). So a flow with no lyrics gives a slightly different Flash song than before, and the Flash song step runs again once.
- **Change the tempo** (a step between the MIDI master and what uses it): plays the song at another tempo while the melody keeps its pace. 148 BPM on a 74 BPM song gives notes twice as long, so the melody is sung as fast as before while the backing moves at 148. **Write the backing again** (on by default) has the arranger write the drums, bass and chord parts for the new tempo; turn it off to stretch every part as written, for parts you edited in a DAW. A melody on odd 16ths can't be halved, so the step then keeps the notes and takes the tempo nearest the old pace, and says so. Works with every Flash engine, because the MIDI master itself changes.
- **Take the style from** (Flash song step, side panel): an audio file whose sound Flash should follow. ACE Music uses 20 seconds of it: **Style passage starts at** chooses which, and empty lets ACE Music take the loudest 20 seconds. Needs the ACE Music app or service at 0.4.4 or newer, with its audio encoder (4.4 GB, in ACE Music's Setup or `acemusic setup --audio-encoder`); the built-in engine can't do it. 4-FAW adds the file to ACE Music's library once and remembers it. Use only recordings you have the rights to: Flash's licence forbids imitating a real singer or artist without consent.

Each step's main settings are on the step itself: the model, the seed, the cover strength, Flash's speed setting, the timing lock and gate. Select a step to see all of its settings in the side panel, with the model's licence and the step's results.

## Licence modes

The model list comes from the model registry. Models that commercial projects can't use (DeFormer, which is non-commercial, and HTDemucs, whose licence is unclear) are greyed out until you switch the project to experimental with the menu at the top. A flow that uses one in a commercial project shows the problem and won't run. What a non-commercial model makes is not for music you sell, and the step's results say so.

## Presets

**Open…** offers Milestone 1c's two methods as starting flows, with the same defaults as `faw m1c`:

- **Flash song, carved:** Flash sings and plays the whole song from the MIDI master; the vocal is separated and the instruments are carved out of the rest, then cleaned up on the MIDI grid.
- **MIDI guides + cover:** every instrument part is played from the MIDI master and restyled by ACE-Step's cover task, then mixed with Flash's separated vocal.
- **Flash song, Stem Fission:** like the first, with Stem Fission v1-Large separating the vocal and carving the drums, bass and other out of the instrumental.

Stem Fission and HTDemucs give drums, bass and other, so guitars, synths and keys all start from the same "other" stem; the timing clean-up then turns each one down where its own part is silent. To take the reverb off the vocal, add **Remove the vocal's reverb** between **Separate the vocal** and **Timing clean-up**. Stem Fission's setup is in [getting-started-windows.md](getting-started-windows.md), step 7. Its **Separation quality** setting (side panel) trades speed for cleaner stems.

## Graph and list

**Graph** is the node view: drag from an output to an input of the same colour, add steps from the left, select a step and press Backspace to remove it. **List** shows the same flow as steps in run order, with each step's model and main settings, for when you don't want to wire anything. A step you add in the list is wired to the latest step that has a matching output.

## Saving

**Save** writes the flow as a recipe file in the project: `data/projects/<project>/flows/<name>.json`. **Open…** lists the flows saved in the project. The file is plain JSON, so you can keep copies or edit it.

## Running, and what reruns

**Run** sends the flow to the backend, which works through it one step at a time on the GPU job queue. Each step keeps its result in `data/flow-cache/`, filed under a key made from the step's type, model, settings and the results feeding it. So:

- A step whose settings and inputs haven't changed is reused, not run again. The badge on each step says **kept** or **will run** before you press Run.
- After you change one step, only that step and the steps after it run again.
- **Run again from here** in the side panel runs a step again even when its result is kept (for example, to try a new random take), and the steps after it.
- A step that fails stops only the steps after it. Other branches still run, and the step shows why it failed.

Moving steps around the screen never causes a rerun. Results are kept until you delete `data/flow-cache`; deleting it is safe and only means the next run starts from the beginning.

Each step's results have play buttons (WAV) or a download link (the MIDI master). The files are in `data/flow-cache/<key>/`.

## Without the browser

```powershell
faw flow presets                          # list the presets
faw flow presets --out my-flows           # write them as recipe files to edit
faw flow check m1c-flash-song             # what would run and what is kept
faw flow run m1c-guide-cover              # run a preset
faw flow run my-flows\m1c-flash-song.json --mode experimental
faw flow run m1c-guide-cover --force cover  # run the cover step and everything after it again
```

`faw run flow run m1c-guide-cover` starts ACE-Step (and Ollama, if used) first, as for `faw m1c`.

## Not in this version

- The effects screen (a pedalboard row per track with bypass switches) is a later step.
- Results land in the flow cache, not as tracks in the project's song view.
- One flow runs at a time, on the same GPU queue as everything else.
