# Built-in ACE Music V1 Flash engine

4-FAW can run ACE Music V1 Flash itself, so the ACE Music desktop app and its service aren't needed. This is the same idea as ComfyUI's Flash support, which loads the model inside ComfyUI's own process, but it reuses Flash's own code and not ComfyUI's.

## How it works

- `faw flash setup` makes a separate Python environment for Flash (by default `data/flash/venv`). Flash's code needs Python 3.12 or newer, PyTorch 2.14 and Transformers 5.20. Those would clash with ACE-Step, so Flash gets an environment of its own. Setup installs PyTorch and then the official `acemusic` package at a pinned release (v0.4.4, was v0.2.2 until January 2027). That package is Apache 2.0, the same licence as 4-FAW.
- `faw flash download --accept-licence` downloads the three model folders the engine reads (`lm/`, `dit/`, `decoder/`, about 13 GB) from the official Hugging Face repository into `data/flash/models`.
- For each render, 4-FAW starts `backend/faw/flash_runner.py` with the Flash environment's Python. The runner starts Flash's own workers: the language model in plain Transformers (no vLLM) and the DiT and audio decoder in PyTorch. It renders one song from our score, with our tempo, key and metre, saves the WAV and exits. The models leave the GPU when it exits, so ACE-Step gets the card back after every render.
- By default the run is staged: the language model finishes and leaves the GPU before the DiT starts. Only one of them uses the card at a time.

The runner calls the same internal pieces as the package's own `python -m acemusic.generate` command. Those pieces aren't a published API, which is why setup pins one release. A newer release may need small changes to the runner.

## Set it up (Windows PowerShell)

```powershell
cd backend
.venv\Scripts\Activate.ps1
faw flash setup            # uses uv if you have it, else Python 3.12 or 3.13 from py.exe
faw flash download --accept-licence
faw flash check
```

`faw flash setup --dry-run` shows every command first. On Windows, setup installs the CUDA 13 build of PyTorch 2.14 from the PyTorch index, the build the official Flash project uses. Pass `--torch-index-url` for another build (an older CUDA, or ROCm), or `--cpu` to try it without a GPU (very slow). If you have no Python 3.12 or newer and no `uv`, install either one first, or pass `--python C:\path\to\python.exe`.

A download that stops part way continues where it stopped when you run the command again. If Hugging Face asks you to sign in for the download, run `data\flash\venv\Scripts\hf auth login` first.

## Use it

Once `faw flash check` reports `"ok": true`, Milestones 1b and 1c use the built-in engine on their own (`FAW_FLASH_ENGINE=auto`). Nothing else changes:

```powershell
$env:FAW_BACKEND="real"
faw m1b --bars 32
faw m1c
```

`data/flash` is relative to the folder you run `faw` from. If the engine isn't there, 4-FAW also looks in `backend/data/flash` and in the repository's `data/flash`, so an engine set up from `backend` is found when you run from the repository root, and the other way round. Anywhere else, set `FAW_FLASH_HOME` to the `flash` folder. If neither the built-in engine nor the ACE Music service can be found, `faw m1b` and `faw m1c` stop before they start and say so.

`--release-flash` isn't needed with the built-in engine, because Flash already leaves the GPU after each render.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `FAW_FLASH_ENGINE` | `auto` | `builtin`, `service` (the ACE Music app or `acemusic service`), or `auto`: built in once it's set up, else the service |
| `FAW_FLASH_HOME` | `data/flash` | Where the Flash environment, models and temporary sessions go |
| `FAW_FLASH_PYTHON` | `FAW_FLASH_HOME/venv` | Use a Flash environment you made yourself |
| `FAW_FLASH_MODELS` | `FAW_FLASH_HOME/models` | Use model folders you already have, for example the desktop app's |
| `FAW_FLASH_LM_BACKEND` | `auto` | The language-model runtime: `auto` picks the fastest installed (`vllm`, else `nanovllm` with Triton, else `transformers`) and retries on `transformers` if it fails. See [getting-started-windows.md](getting-started-windows.md#flash-speed) |
| `FAW_FLASH_BITS` | empty | Language-model precision for `nanovllm` and `vllm`: 4, 8 or 16 (empty: Flash's default, 4) |
| `FAW_FLASH_STAGED` | `1` | `0` keeps the language model and the DiT on the GPU together (faster, needs more memory) |
| `FAW_FLASH_TIMEOUT_S` | `2400` | Longest wait for one render; the run is stopped after that |

If you already have the desktop app, you can point `FAW_FLASH_MODELS` at its models folder and skip the download. That folder needs the BF16 `lm/` folder as well as `dit/` and `decoder/`, because the Transformers runtime doesn't read the INT8 one.

## What to expect

- **Speed:** with only the basics installed, the language model runs on plain Transformers, the slowest runtime, and one render of a full song took 801 seconds on a 16 GB RTX 4080. `faw flash speedup` (included in a new `faw flash setup`) adds Triton, the flash-linear-attention kernel and compressed-tensors, so the faster `nanovllm` runtime and the faster DiT kernel can be used. Flash's own figures put `nanovllm` at about 5 times the speed of Transformers; that hasn't been measured on 4-FAW's side. If the faster runtime fails, the render is retried on Transformers. Each render also loads the models from disk again.
- **Memory:** the language model runs in BF16, about 4 GB of weights for 2B parameters, and staging keeps it off the card while the DiT runs. This hasn't been measured on a 16 GB card yet. If ACE-Step's server already fills the GPU, start it after the Flash methods have finished.
- **Not checked yet:** the engine was checked against the real `acemusic` 0.2.2 code up to the point where its workers start. For 0.4.4 the pieces the runner calls were compared by reading the code: they and `acemusic.generate`'s use of them are unchanged, and so are the pinned PyTorch, Transformers and speed-up versions. Rendering with the real models hasn't been tried, because the build machine has no GPU and can't reach Hugging Face.

## Updating to acemusic 0.4.4

`faw flash check` says when the Flash environment has an older `acemusic` than 4-FAW pins. Run `faw flash setup` again: it installs the new code into the same environment, and the models stay. If 0.4.4 gives you trouble, `faw flash setup --version v0.2.2` puts the old one back.

What 0.4.4 changes for the built-in engine is mostly under the hood: the renders are the same model and the same weights. The covers work (style from a song, tempo, instrumental) and the memory sharing between the writing model and the music models are in ACE Music's app and service. 4-FAW does the tempo change and the instrumental score itself, so those work with this engine too; taking a style from a song needs the service.

## Licences

- `acemusic` (Flash's code): Apache 2.0, used as an installed package. No ComfyUI code is used; ComfyUI is GPL-3.0.
- Flash weights: ACE Music v1 Flash Community License. `faw flash download` shows where to read it and asks for `--accept-licence`. Among its terms, a music service or app offered to others needs a separate written licence from ACE Music.
