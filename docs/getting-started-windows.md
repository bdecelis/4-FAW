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

### 7. Stem Fission (optional, MIT)

Stem Fission is Meta's separator: it splits a song into vocals, drums, bass and other, and a second model takes the reverb off a vocal. Its code and weights are under the MIT licence, so commercial projects can use it, but its training data isn't stated, so check that before you sell music made with its stems. In the flow editor it's a model choice in **Separate the vocal** and **Carve out instruments**, and the model behind **Remove the vocal's reverb**.

1. Set up its own environment (about 3 GB, mostly PyTorch):

   ```powershell
   faw stemfission setup
   ```

2. Download the model you want. No Hugging Face account is needed.

   ```powershell
   faw stemfission download                              # v1-Large, 4.1 GB, about 7 GB of GPU memory
   faw stemfission download --model v1-Small             # 1.8 GB, about 4 GB of GPU memory, faster
   faw stemfission download --model dereverb-v1-Large    # 3.6 GB, for "Remove the vocal's reverb"
   ```

3. Check it:

   ```powershell
   faw stemfission check
   faw stemfission check --model v1-Small
   ```

Stem Fission starts, separates and exits for each song, so it only holds GPU memory while it runs. On a 16 GB card it can still run out of memory while ACE-Step's server is running; the step then says so, and you can pick v1-Small or run `faw stop` first. To use it in `faw m1c` instead of HTDemucs: `faw m1c --stem-separator stem-fission`.

### 8. GroovaMusic (optional, experimental, academic research only)

GroovaMusic Producer (Ant Group) makes a whole sung song, as one 48 kHz stereo mix, from a style prompt and your lyrics. It's a song generator like Flash, not a separator; a separator after it (Stem Fission, step 7) gives the vocal and the instrumental. It takes no MIDI master, so its song won't follow 4-FAW's chords or melody; its **Score planning** setting has it write an ABC score of its own first.

Its code and weights are under the **GroovaMusic Academic Research License**: non-commercial academic research only. The licence prohibits commercial use, production use or use in a routine operational workflow, offering it to others as a music service, and using what it makes to train other AI models. So 4-FAW only lets experimental projects use it, and what it makes is not for music you sell or release. Whether your own use counts as research is for you to decide after reading [the licence](https://github.com/inclusionAI/GroovaMusic/blob/93e17df9332a83ea4ce8ccafe55381a8af42f783/LICENSE.txt). Its training data isn't stated.

1. Set up its own environment (about 3 GB, mostly PyTorch 2.9.1, the version GroovaMusic pins). This also downloads GroovaMusic's code and tries to install Triton for Windows, which makes it faster; if Triton fails, it still runs.

   ```powershell
   faw groova setup
   ```

2. Download the Producer weights (about 5 GB; the model card gives no sizes). It shows the licence terms first and downloads only with `--accept-licence`:

   ```powershell
   faw groova download --accept-licence
   ```

3. Check it, then try one song without the app:

   ```powershell
   faw groova check
   faw groova song --style "Moody synth-pop, female vocal, 100 bpm" --lyrics-file my-lyrics.txt --out groova-test.wav
   ```

In the flow editor it's the step **GroovaMusic song** (Render group), and the preset **GroovaMusic song, Stem Fission** (experimental only) chains it with Stem Fission's vocal split and de-reverb. Switch the project to **Experimental** first.

**GPU memory.** GroovaMusic doesn't publish a figure. It's about 2.2 billion parameters (about 5 GB of weights), and 4-FAW's estimate for a run is 8 to 10 GB. It starts, makes the song and exits, so it only holds memory while it runs, and each run notes how much it used at its peak. On a 16 GB card it probably won't fit beside ACE-Step's server and Flash at once, so before a GroovaMusic run: keep **Free the GPU afterwards** on in any Flash step, and run `faw stop` if ACE-Step's server is running and the step runs out of memory. Without Triton, GroovaMusic runs uncompiled, which is slower; `FAW_GROOVA_COMPILE=off` forces that if compiling fails.

### 9. Ollama (optional)

The planner asks a local language model for the song's score. Without Ollama it uses its rule-based score, which Milestone 1c is built around anyway. If you want it, install Ollama from ollama.com and run `ollama pull gpt-oss:20b`. `faw start` starts it when it isn't running.

## Each time: run a test

**One click:** double-click `Start-4FAW.cmd` in the 4-FAW folder. It activates the environment, runs `faw start` (which starts ACE-Step in a window of its own, and Ollama if installed, then waits until they answer), and leaves you at a prompt. Type the test there:

```
faw m1c
```

**One line**, from an activated terminal: `faw run` starts what's needed and then runs the command.

```powershell
faw run m1c --lyrics-file my-lyrics.txt --key "E minor" --bpm 96
faw run m1c --mode experimental --stem-separator deformer
```

Other commands:

- `faw status` shows what is running.
- `faw stop` stops what `faw start` started. Closing ACE-Step's window stops it too.
- `faw m1c --reuse data\experiments\m1c-<date>-<time>` runs again from an earlier run's song and Flash render, without the Flash wait.

## The flow editor

The flow editor is a screen in the app where you rewire the pipeline, pick a model for each step and run it. See [flow-editor.md](flow-editor.md) for how it works.

### Once, after pulling the flow editor

The flow editor adds one package to the browser UI (React Flow), so install the UI's packages again and rebuild it, from an activated terminal in the 4-FAW folder:

```powershell
cd frontend
npm install
npm run build
cd ..
```

`npm install` also lists any security notices npm has for the packages; they don't stop the build.

### Each time

1. Start what the real models need, then the app:

   ```powershell
   faw start
   faw serve
   ```

   Or double-click `Start-4FAW.cmd` and type `faw serve` at its prompt.

2. Open http://127.0.0.1:8000 in Chrome, open or make a project, and click **Flow editor** at the top.
3. Pick a preset under **Open…**, change what you like, and press **Run**. The Jobs panel on the right shows progress; each step shows **running**, **done**, **kept** or **failed**.
4. Press **Save** to keep the flow in the project.

To run DeFormer or HTDemucs in a flow, switch the project to **Experimental** with the menu at the top of the flow editor first. Stem Fission runs in commercial projects too; the preset **Flash song, Stem Fission** uses it for the vocal and the instruments (set it up first, step 7). GroovaMusic (step 8) runs only in experimental projects.

If you'd rather not use the browser, `faw run flow run m1c-flash-song` runs a preset from the terminal (see [flow-editor.md](flow-editor.md), "Without the browser").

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
- **Triton or the kernel fails to install:** `faw flash speedup` skips that step and Flash keeps working on the slower runtime.
- **DeFormer download refused:** accept the form on its Hugging Face page and run the `hf.exe auth login` step again.
- **The Flow editor button is missing, or the screen is blank:** the UI wasn't rebuilt after pulling. Run the "Once, after pulling the flow editor" steps above.
- **A Stem Fission step says the GPU ran out of memory:** pick Stem Fission v1-Small in that step, or run `faw stop` to stop ACE-Step, and press Run again.
- **A GroovaMusic step says the GPU ran out of memory:** run `faw stop` to stop ACE-Step, make sure no Flash step before it has **Free the GPU afterwards** turned off, or lower **Longest length**, and press Run again.
- **A GroovaMusic step fails while compiling (a Triton or Inductor error):** run `faw settings set GROOVA_COMPILE off` and press Run again; it then runs uncompiled.
- **A flow step fails at once:** its message says what isn't set up (for example the vocal separator's model path, or ACE-Step not running). Fix that and press Run again; the steps that worked are kept.
