# Future Audio Workstation (4-FAW)

A local, browser-based music workstation where songs are made from words: describe a song and get a set of tempo- and key-locked stems, then change any single stem by describing it. "If you can describe it, you can create it."

This repository holds the Phase 1 prototype. This first pull request covers **Milestone 0 (foundations)** and **Milestone 1 (first stems)** from the Phase 1 plan:

- A Python backend (FastAPI) with a project folder format (SQLite plus content-hashed audio), a model registry with licence tiers, commercial and experimental project modes, and one GPU job queue that runs model work one job at a time.
- An arrangement planner that turns a description into a plan of stems using a local language model (Ollama), with a rule-based fallback.
- Stem generation with ACE-Step 1.5, one stem at a time, each stem listening to the stems it depends on (the "layered" default), plus the fallback path (full mix, extract each stem, remake each with cover). Every take is saved with its recipe: task, model, prompt, seed, settings and the exact takes it listened to.
- "Throw out and re-imagine": make a new take of any stem; stems made against the old version are marked.
- A browser UI (React, Web Audio) with transport, bar grid, sections, tracks with waveforms, mute, solo, gain, pan, take switching, the plan editor, and job progress.
- The **Milestone 1 test runner**, which builds the same song three ways, tests whether ACE-Step's vocals layer follows lyrics, and writes a report, a listening sheet and plain WAV files.

The cloud machine this was written on has no GPU, so every model call has a stand-in (a small rule-based synthesiser and planner) and all 51 automated tests run against those. The real models run on your NVIDIA PC; the steps are below.

## Layout

```
backend/                 Python package `faw`
  faw/api.py             HTTP + WebSocket API, serves the built UI
  faw/project_store.py   Project folders: SQLite + audio named by SHA-256
  faw/registry.json      Model registry: licence, tier, conditions, tasks
  faw/registry.py        Licence modes and the licence audit
  faw/jobs.py            One GPU job queue
  faw/planner.py         Arrangement planner (Ollama or OpenAI-style server)
  faw/pipeline.py        Layered build, fallback build, regenerate
  faw/models/            Model adapters: ACE-Step 1.5 (REST API) and the test synthesiser
  faw/analysis.py        Grid, tempo, bleed and level checks
  faw/experiments.py     Milestone 1 test runner and report
  faw/cli.py             `faw serve | check | plan | m1`
  tests/                 pytest suite
frontend/                React + TypeScript + Vite UI
docs/milestone-1.md      How to run and judge the Milestone 1 tests
```

## Try it without models (any computer)

Needs Python 3.11+ and Node 20+.

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
pytest                             # 44 backend tests

cd ../frontend
npm install
npm test                           # 7 UI tests
npm run build                      # the backend serves this build

cd ..
faw serve                          # open http://127.0.0.1:8000
```

These commands work the same in Windows PowerShell, one line at a time, apart from the activate line.

In this test mode the "stems" are simple synthesised parts on the grid. They prove the app works end to end; they are not music to judge.

## Run it with the real models on your NVIDIA PC

The reference machine is a PC with an NVIDIA GPU of 16 GB or more. Three programs run side by side: ACE-Step 1.5 (music), Ollama (language model) and this app.

**[docs/getting-started-windows.md](docs/getting-started-windows.md) lists every manual step in order**, from install to a run. Once set up, double-click `Start-4FAW.cmd` (it starts ACE-Step and the rest, then gives you a prompt), or run `faw run m1c` from an activated terminal. Settings go in `faw.env` (`faw settings set KEY VALUE`), so you don't need `$env:` lines.

### 1. Install the basics

- A current NVIDIA driver.
- Git, Python 3.11, Node 20 LTS.
- `uv`, which ACE-Step uses to install itself:
  - Windows PowerShell: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
  - Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

### 2. ACE-Step 1.5 (music model)

ACE-Step runs in its own folder with its own Python environment, and this app talks to it over its local REST API.

```bash
git clone https://github.com/ACE-Step/ACE-Step-1.5.git
cd ACE-Step-1.5
uv sync
```

Start its API server with the **base** model, which is the one that can add a stem to existing audio (lego), extract and complete. Models download on first run.

```bash
# Linux
ACESTEP_CONFIG_PATH=acestep-v15-base uv run acestep-api

# Windows PowerShell
$env:ACESTEP_CONFIG_PATH="acestep-v15-base"; uv run acestep-api
```

It listens on http://127.0.0.1:8001. Leave it running. ACE-Step switches on CPU offload by itself on GPUs under 16 GB.

### 3. Ollama (language model for the arrangement planner)

Install Ollama from ollama.com, then:

```bash
ollama pull gpt-oss:20b
```

The app asks Ollama to unload the model right after each plan, so the GPU is free for ACE-Step. Devstral also works: set `FAW_LLM_MODEL=devstral`.

### 4. This app

In Windows PowerShell, from the folder you cloned this repository into:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
cd ..\frontend
npm install
npm run build
cd ..
```

On Linux the same, with `source .venv/bin/activate` and forward slashes.

Notes for Windows:

- Run each command on its own line. The `&&` chaining in some guides doesn't work in Windows PowerShell 5.1.
- If `Activate.ps1` stops with "running scripts is disabled on this system", Windows is blocking PowerShell scripts for your account. You can allow local scripts once with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or skip activating and call the venv's programs directly, for example `backend\.venv\Scripts\faw.exe serve`.
- Each new PowerShell window needs the venv activated again, and `$env:` settings only last for that window.
- Run `faw` from the repository folder (the one holding `backend` and `frontend`), because projects and reports go in a `data` folder under wherever you run it.

Switch the app to the real models and check that it can reach them:

```bash
# Windows PowerShell
$env:FAW_BACKEND="real"
faw check

# Linux
export FAW_BACKEND=real
faw check
```

`faw check` prints what ACE-Step and Ollama report. If ACE-Step names its base model differently in `models`, set `FAW_ACESTEP_BASE_MODEL` to that name.

Then start the app and open http://127.0.0.1:8000 in Chrome:

```bash
faw serve
```

### 5. Run the Milestone 1 tests

Either use the **Milestone 1 tests** panel on the right of the UI, or the command line:

```bash
faw m1                                   # default song, 8 bars, all methods, vocals test
faw m1 --description "slow cinematic piano and strings in D minor" --bars 16
```

See [docs/milestone-1.md](docs/milestone-1.md) for what each test does, where the report and WAV files go, and how to record the two decisions Milestone 1 exists for.

### 6. Run the Milestone 1b tests (score-first stems)

Milestone 1b writes the song as a score first and builds stems from it. It needs ACE Music V1 Flash as a fourth program, plus two optional extras.

**ACE Music V1 Flash.** The simplest install is the desktop app for Windows or Linux from the [latest release](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest); on first launch it picks the build for your GPU (INT8 on a 16 GB card) and downloads the models. The project's page also gives a one-line terminal installer for the `acemusic` command. Either way, start the service (open the desktop app, or run `acemusic service start`) and it listens on http://127.0.0.1:23765. If that port is taken it moves to the next free one: `acemusic ps` shows where, and `FAW_FLASH_URL` tells this app.

**Or let 4-FAW run Flash itself, with no ACE Music app:** `faw flash setup`, then `faw flash download --accept-licence`, then `faw flash check`. This makes a separate Python environment with Flash's official code and downloads the models (about 13 GB). Milestone 1b then uses it on its own. It is slower than the app, and Flash leaves the GPU after every render. See [docs/flash-engine.md](docs/flash-engine.md).

**Optional: FluidSynth and a General MIDI SoundFont** for more realistic guide renders. Put `fluidsynth` on your PATH and point `FAW_SOUNDFONT` at a `.sf2` file whose licence suits you. Without them the built-in synth renders the guides.

**Optional: Basic Pitch** (`pip install basic-pitch` in this app's venv) adds a note-by-note check to the report. It is a large install; the test runs without it.

Check that the app can reach Flash, then run the test. `--release-flash` stops the Flash service after its renders so ACE-Step has the GPU to itself; leave it out if your card holds both.

```powershell
# Windows PowerShell
$env:FAW_BACKEND="real"
faw check --flash
faw m1b --bars 32 --release-flash
```

```bash
faw m1b --description "slow cinematic piano and strings" --key "D minor" --bars 16
faw m1b --methods guide_cover --strengths 0.6,0.8    # only the guide-stem method
```

See [docs/milestone-1b.md](docs/milestone-1b.md) for what each method does, the new numbers in the report, and the decisions it is for.

### 7. Run the Milestone 1c tests (a MIDI-first song, stems carved out)

Milestone 1c makes one MIDI file the master for the whole song, sets the lyrics one syllable per note, takes the vocal out of Flash's song with a vocal separator, mutes every stem where its MIDI part is silent, and nudges stems onto the grid. It uses Flash and ACE-Step as Milestone 1b does. The vocal separator is optional: [audio.cpp](https://github.com/0xShug0/audio.cpp) with Mel-Band RoFormer, set up as [docs/milestone-1c.md](docs/milestone-1c.md) describes.

```powershell
$env:FAW_BACKEND="real"
faw check --separator
faw m1c --release-flash
```

```bash
faw m1c --lyrics-file my-lyrics.txt --lyric-lines
faw m1c --midi data/experiments/m1c-.../score/song.mid   # rerun from a MIDI master you edited in a DAW
```

See [docs/milestone-1c.md](docs/milestone-1c.md) for what changed, the output files and the decisions it is for.

## Settings

Settings come from environment variables, then from `faw.env` next to this README (and one in the folder you run from). `faw settings` shows them; `faw settings set KEY VALUE` saves one.

| Variable | Default | Meaning |
|---|---|---|
| `FAW_BACKEND` | `mock` | `real` uses ACE-Step and Ollama; `mock` uses the test synthesiser |
| `FAW_DATA_DIR` | `./data` | Where projects and test reports go |
| `FAW_ACESTEP_URL` | `http://127.0.0.1:8001` | ACE-Step API server |
| `FAW_ACESTEP_API_KEY` | empty | Set if you started ACE-Step with `--api-key` |
| `FAW_ACESTEP_BASE_MODEL` | `acestep-v15-base` | Base model name as ACE-Step reports it |
| `FAW_ACESTEP_TIMEOUT_S` | `900` | Longest wait for one generation |
| `FAW_LLM_PROVIDER` | `ollama` | `ollama`, or `openai` for an OpenAI-style server such as llama.cpp |
| `FAW_LLM_URL` | `http://127.0.0.1:11434` | Language model server |
| `FAW_LLM_MODEL` | `gpt-oss:20b` | Model name on that server |
| `FAW_FLASH_URL` | `http://127.0.0.1:23765` | ACE Music V1 Flash service (Milestone 1b) |
| `FAW_FLASH_TIMEOUT_S` | `2400` | Longest wait for one Flash render |
| `FAW_FLASH_ENGINE` | `auto` | `cpp` (acemusic.cpp), `builtin` (4-FAW runs Flash itself in Python), `service`, or `auto`: acemusic.cpp once it is set up, with the built-in engine as its fallback, else built in once `faw flash setup` has run. More in [docs/flash-engine.md](docs/flash-engine.md) |
| `FAW_ACEMUSIC_DIR` | empty | The acemusic.cpp folder (with `acemusic-generate.exe`) |
| `FAW_ACEMUSIC_MODELS` | that folder's `models` | acemusic.cpp's GGUF models (`faw native models acemusic`) |
| `FAW_ACEMUSIC_DEVICE` | empty | `Vulkan0` for the Vulkan build, `cpu` to force the processor |
| `FAW_FLASH_HOME` | `data/flash` | The built-in engine's environment and models |
| `FAW_FLUIDSYNTH` | `fluidsynth` | FluidSynth program for guide renders (optional) |
| `FAW_SOUNDFONT` | empty | General MIDI `.sf2` file for FluidSynth; empty uses the built-in synth |
| `FAW_AUDIOCPP_CLI` | empty | audio.cpp's `audiocpp_cli` program for separation (Milestone 1c); empty looks on the PATH |
| `FAW_AUDIOCPP_BACKEND` | `best` | `cuda`, `vulkan`, `cpu`, `metal` or `best` |
| `FAW_AUDIOCPP_ARGS` | empty | Extra arguments passed to audio.cpp |
| `FAW_VOCAL_SEPARATOR_MODEL` | empty | Mel-Band RoFormer model file or folder; empty means no vocal separator |
| `FAW_VOCAL_SEPARATOR_FAMILY` | `mel_band_roformer` | audio.cpp family for a model folder |
| `FAW_STEM_SEPARATOR_MODEL` | empty | HTDemucs model file or folder (optional, experimental projects only) |
| `FAW_STEM_SEPARATOR_FAMILY` | `htdemucs` | `htdemucs`, `htdemucs_6stems`, or `deformer` (experimental, non-commercial) |
| `FAW_FLASH_LM_BACKEND` | `auto` | Flash's language-model runtime: the fastest installed, retried on `transformers` if it fails |
| `FAW_FLASH_BITS` | empty | Language-model precision for the faster runtimes: 4, 8 or 16 |
| `FAW_DEFORMER_HOME` | `data/deformer` | DeFormer's environment and checkpoints |
| `FAW_DEFORMER_CHECKPOINT` | `FAW_DEFORMER_HOME/checkpoints/deformer_m.pt` | Which DeFormer checkpoint |
| `FAW_DEFORMER_DEVICE` | `cuda` | `cuda` or `cpu` |
| `FAW_DETTATO_HOME` | `data/dettato` | dettato's environment and models (render check) |
| `FAW_DETTATO_PYTHON` | empty | Use another environment's Python for dettato |
| `FAW_DETTATO_DEVICE` | `cuda` | `cuda` or `cpu` |
| `FAW_RENDER_CHECK` | empty | `dettato` runs the render check in every experimental Milestone 1c run |
| `FAW_CHORD_CHECK` | off | `1` adds the per-bar chord check to every Milestone 1c report |
| `FAW_ALIGN_FIRST_BEAT` | off | `1` moves Flash's song so its first beat meets the score's, when the offset is clear |
| `FAW_FIRST_BEAT_MAX_S` | `2.0` | The widest first-beat move searched, in seconds |
| `FAW_ACESTEP_DIR` | empty | The ACE-Step 1.5 folder, so `faw start` can start its server |
| `FAW_ACESTEP_START` | `uv run acestep-api` | The command `faw start` runs there |
| `FAW_ACESTEP_CONFIG` | `acestep-v15-base` | The model ACE-Step loads (its `ACESTEP_CONFIG_PATH`) |
| `FAW_ACESTEP_ENGINE` | `auto` | `cpp` (acestep.cpp's ace-server), `python`, or `auto`: acestep.cpp once it is set up, with the Python server as its fallback |
| `FAW_ACESTEP_CPP_DIR` | empty | The acestep.cpp folder (with `ace-server.exe`) |
| `FAW_ACESTEP_CPP_MODELS` | that folder's `models` | acestep.cpp's GGUF models (`faw native models acestep`) |
| `FAW_ACESTEP_CPP_URL` | `http://127.0.0.1:8085` | Where ace-server listens |
| `FAW_ACESTEP_CPP_BASE` / `_TURBO` | `acestep-v15-base-Q8_0` / `acestep-v15-turbo-Q8_0` | The DiT models ace-server renders with |
| `FAW_SETTINGS_FILE` | `faw.env` | Read settings from this file instead of `faw.env` |

## Developing

Run the backend with reload and the UI with Vite's dev server (it forwards `/api` and `/ws` to port 8000):

```bash
faw serve --reload                # in one terminal
```

```bash
cd frontend                       # in a second terminal
npm run dev                       # http://127.0.0.1:5173
```

## Licences

This code is Apache 2.0. Each model has its own licence, recorded in `backend/faw/registry.json` as checked on 15 Dec 2026. Commercial projects can only run models in the open and conditional tiers; experimental projects can run all of them. The registry records what each licence says; it is not legal advice.

## Not in this pull request

- Stable Audio 3 adapter. Seed option B (an instrument-only prompt for the first stem) uses ACE-Step's text-to-music as a stand-in for now.
- Repainting a bar range from the UI, alternate-take auditioning in context (Milestone 2).
- Describable Faust effects (Milestone 3), audio import with separation (Milestone 4), export and the provenance file (Milestone 5).
