# Getting started on Windows: every manual step

This page lists everything you do by hand to run the 4-FAW tests with the real models, in order. Most of it happens once. After that, a run takes a double-click and one command.

All commands are for Windows PowerShell, run from the folder you cloned 4-FAW into (the one with `README.md` in it) unless a step says otherwise.

## Once: set up

### 1. 4-FAW itself

Follow "4. This app" in the [README](../README.md): make `backend\.venv` and install the app into it. Then activate it whenever you open a new terminal:

```powershell
backend\.venv\Scripts\Activate.ps1
```

### 2. Your settings file

Settings live in `faw.env` next to `README.md`, so you set them once instead of typing `$env:...` lines every time. `faw settings set` writes them for you:

```powershell
faw settings set BACKEND real
faw settings set ACESTEP_DIR "E:\AI\ACE-Step-1.5"
faw settings                      # shows the file it read and every setting in use
```

`faw.env.example` lists the settings you are most likely to want. Environment variables still win over the file, so an old `$env:FAW_...` line in your PowerShell profile overrides it.

### 3. ACE-Step 1.5

Follow "2. ACE-Step 1.5" in the [README](../README.md): install [uv](https://docs.astral.sh/uv/), clone ACE-Step 1.5 and run `uv sync` in its folder. Then tell 4-FAW where it is (step 2 above, `ACESTEP_DIR`). You don't need to start it yourself any more: `faw start` does that.

The first start downloads ACE-Step's models, which takes a while.

### 4. ACE Music Flash (built in, no app)

```powershell
faw flash setup
faw flash download --accept-licence     # read the licence it shows first
faw flash check
```

`faw flash setup` now also installs the speed-ups (below). If you set Flash up before they existed, add them to the environment you have:

```powershell
faw flash speedup
faw flash check
```

`faw flash check` shows `"lm_backend"`, the language-model runtime the next render will use. See "Flash speed" below.

### 4a. The C++ engines: acemusic.cpp and acestep.cpp (optional, faster)

[acemusic.cpp](https://github.com/betweentwomidnights/acemusic.cpp) runs ACE Music Flash, and [acestep.cpp](https://github.com/betweentwomidnights/acestep.cpp) runs ACE-Step 1.5, as native programs with no Python. Once they are in place 4-FAW uses them first: Flash renders through `acemusic-generate`, following the same ABC score, and `faw start` starts acestep.cpp's `ace-server` instead of ACE-Step's Python server. Steps 3 and 4 stay as the fallbacks (see "If a C++ engine fails" below), so keep them if you have them.

Both are MIT-licensed code. The models they download are the same weights under the same licences as before: the ACE Music v1 Flash Community License for Flash, MIT for ACE-Step 1.5.

**acemusic.cpp (Flash)**

1. Open acemusic.cpp's [releases page](https://github.com/betweentwomidnights/acemusic.cpp/releases) and download the newest Windows zip for your graphics card: the CUDA one for an NVIDIA card, the Vulkan one otherwise. (4-FAW was written against v0.1.11.)
2. If Windows marks the zip as downloaded from the internet, right-click it, choose **Properties**, tick **Unblock** and press OK before you extract it.
3. Extract it to a folder of its own, for example `E:\AI\acemusic.cpp`. `acemusic-generate.exe` should be in that folder or in its `bin` folder.
4. Tell 4-FAW where it is, and fetch the models (read the licence it names first):

   ```powershell
   faw settings set ACEMUSIC_DIR "E:\AI\acemusic.cpp"
   faw native models acemusic --accept-licence
   ```

   The models go into the folder's `models` folder, each file checked against the checksum list that acemusic.cpp pins. To keep them elsewhere, set `ACEMUSIC_MODELS` first. If a download stops, run the same command again and it carries on.
5. With the Vulkan build, also run `faw settings set ACEMUSIC_DEVICE Vulkan0`. To force the processor instead of the graphics card, use `cpu` (slow).

**acestep.cpp (ACE-Step)**

1. Open acestep.cpp's [releases page](https://github.com/betweentwomidnights/acestep.cpp/releases) and download the newest Windows zip for your graphics card, as above. (4-FAW was written against v0.1.9.) Unblock it if Windows asks, as above.
2. Extract it to a folder of its own, for example `E:\AI\acestep.cpp`. `ace-server.exe` should be in that folder or in its `bin` folder.
3. Tell 4-FAW where it is, and fetch the models:

   ```powershell
   faw settings set ACESTEP_CPP_DIR "E:\AI\acestep.cpp"
   faw native models acestep
   ```

   This fetches the VAE, the text encoder, the 4B language model and the base and turbo DiTs (8-bit). The base DiT is the one 4-FAW needs for lego, extract and complete. If your card runs short of memory, use `--lm 1.7B` for a smaller language model.

**Then check both:**

```powershell
faw native check
```

Each part shows `"ok": true` once its program and models are in place. `faw start` now starts `ace-server` in a window of its own on port 8085 (set `ACESTEP_CPP_URL` to change it), and `faw status` shows it.

**If a C++ engine fails:** when acemusic.cpp's render fails, the built-in Python Flash engine (step 4) renders instead, if it is set up, and the run's report says so. When acestep.cpp fails, 4-FAW uses ACE-Step's Python server (step 3), but only if that server is already running, since both on one card at once may not fit. To go back to the Python engines for good:

```powershell
faw settings set FLASH_ENGINE builtin
faw settings set ACESTEP_ENGINE python
```

and `auto` puts the C++ engines first again.

### 5. The vocal separator (audio.cpp, optional but recommended)

Follow "Set up the vocal separator" in [milestone-1c.md](milestone-1c.md), then save the two paths:

```powershell
faw settings set AUDIOCPP_CLI "E:\AI\audiocpp\audiocpp_cli.exe"
faw settings set VOCAL_SEPARATOR_MODEL "E:\AI\audiocpp\models\mel-band-roformer-q8_0.gguf"
faw check --separator
```

### 6. DeFormer (optional, experimental, non-commercial)

DeFormer splits a song into 12 stems. Its code and checkpoints are under CC BY-NC 4.0, so 4-FAW only uses it in experimental projects, and music made with its stems is not for sale. See "DeFormer" in [milestone-1c.md](milestone-1c.md).

1. Make a Hugging Face account if you don't have one, open [huggingface.co/facebook/DeFormer](https://huggingface.co/facebook/DeFormer), and accept its access form. The checkpoints are gated, so the download fails until you have.
2. Make a Hugging Face access token (your profile, Settings, Access Tokens; "Read" is enough).
3. Set up DeFormer's own environment (about 3 GB, mostly PyTorch):

   ```powershell
   faw deformer setup
   ```

4. Sign in to Hugging Face from that environment once, pasting the token when asked:

   ```powershell
   data\deformer\venv\Scripts\hf.exe auth login
   ```

5. Download the checkpoint and check it:

   ```powershell
   faw deformer download --accept-licence    # read the licence note it shows first
   faw deformer check
   ```

### 7. dettato, the render check (optional, experimental)

dettato transcribes a recording back to MIDI. Milestone 1c can use it to check each render against the MIDI master: it transcribes Flash's song, every cleaned stem and the plain guide renders, and the report says how many of the written notes each one played, on time and in tune. Its code and weights are Apache-2.0. Some of its training data carries non-commercial terms, so 4-FAW runs it in experimental projects only (see "Render check" in [milestone-1c.md](milestone-1c.md)).

1. Set up dettato's own environment (about 3 GB, mostly PyTorch):

   ```powershell
   faw dettato setup
   ```

   To save the space, you can point 4-FAW at an environment that already has PyTorch, such as DeFormer's, and install dettato there instead: `faw settings set DETTATO_PYTHON "data\deformer\venv\Scripts\python.exe"`, then run the command `faw dettato setup` prints.

2. Download its four models (28M parameters in all; no sign-in needed) and check it:

   ```powershell
   faw dettato download
   faw dettato check
   ```

   Without the download, dettato fetches the models from Hugging Face on its first run.

3. Try it on its own, if you like: `faw dettato transcribe song.wav --out song-notes.json`.

4. Turn it on for a run, or for every run:

   ```powershell
   faw run m1c --mode experimental --render-check
   faw settings set RENDER_CHECK dettato      # every Milestone 1c run in experimental mode
   ```

### 8. Ollama (optional)

The planner asks a local language model for the song's score. Without Ollama it uses its rule-based score, which Milestone 1c is built around anyway. If you want it, install Ollama from ollama.com and run `ollama pull gpt-oss:20b`. `faw start` starts it when it isn't running.

## Each time: run a test

**One click:** double-click `Start-4FAW.cmd` in the 4-FAW folder. It activates the environment, runs `faw start` (which starts ACE-Step, or acestep.cpp's server once step 4a is done, in a window of its own, and Ollama if installed, then waits until they answer), and leaves you at a prompt. Type the test there:

```
faw m1c
```

**One line**, from an activated terminal: `faw run` starts what's needed and then runs the command.

```powershell
faw run m1c --lyrics-file my-lyrics.txt --key "E minor" --bpm 96
faw run m1c --mode experimental --stem-separator deformer
faw run m1c --chord-check --align-first-beat
```

`--chord-check` and `--align-first-beat` are options described in [milestone-1c.md](milestone-1c.md#chord-check-option). To have every run use them, save them once: `faw settings set CHORD_CHECK 1` and `faw settings set ALIGN_FIRST_BEAT 1`. Neither needs anything installed.

Other commands:

- `faw status` shows what is running.
- `faw stop` stops what `faw start` started. Closing ACE-Step's window stops it too.
- `faw m1c --reuse data\experiments\m1c-<date>-<time>` runs again from an earlier run's song and Flash render, without the Flash wait.

## Flash speed

Flash's language model can run on three runtimes. With `FAW_FLASH_LM_BACKEND=auto` (the default), 4-FAW picks the fastest one installed in the Flash environment:

| Runtime | Needs | Speed (Flash's own figures) |
|---|---|---|
| `vllm` | vLLM (`faw flash speedup --vllm`) | Fastest; what the ACE Music app uses |
| `nanovllm` | Triton and compressed-tensors (`faw flash speedup`) | About 5 times faster than `transformers` at 4 bits, measured on an AMD card |
| `transformers` | Nothing extra | The slow baseline your 13-minute render used |

The flash-linear-attention kernel, also from `faw flash speedup`, makes each DiT step about a third faster (Flash's figure on an RTX 3080).

These are Flash's measurements, not 4-FAW's. If a faster runtime fails on your card, the render is tried again on `transformers` and the report says so, so a failed speed-up costs one failed start, not the run. To pin a runtime, set `FAW_FLASH_LM_BACKEND` to `transformers`, `nanovllm` or `vllm`; a pinned runtime is not retried. `FAW_FLASH_BITS` (4, 8 or 16) sets the language model's precision for `nanovllm` and `vllm`.

`--vllm` installs a community build of vLLM for Windows, the one Flash's own project installs. It is a third-party binary, so it is opt-in.

## If something goes wrong

- **`faw start` says ACE-Step is missing:** set `ACESTEP_DIR` (step 2). If it says `uv` isn't on the PATH, install uv or set `FAW_ACESTEP_START` to the command you use.
- **ACE-Step doesn't answer within 15 minutes:** look at its window. The first start downloads models; run `faw start` again once it finishes.
- **A test stops before it starts:** it checked Flash and ACE-Step first and says which one isn't reachable and how to start it.
- **`faw native check` says a program is missing:** check that `ACEMUSIC_DIR` or `ACESTEP_CPP_DIR` points at the folder you extracted, with the `.exe` in it or in its `bin` folder.
- **acemusic.cpp fails on a Vulkan card:** set `ACEMUSIC_DEVICE` to `Vulkan0` (step 4a). The run's report shows the program's own error.
- **ace-server's window closes at once:** a model is missing or the wrong build for your card. Run `faw native check`, then `faw native models acestep` again.
- **Triton or the kernel fails to install:** `faw flash speedup` skips that step and Flash keeps working on the slower runtime.
- **DeFormer download refused:** accept the form on its Hugging Face page and run the `hf.exe auth login` step again.
