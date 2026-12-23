"""Settings, read from environment variables (all prefixed FAW_).

Defaults suit a single local machine: the backend on port 8000, the ACE-Step 1.5
API server on port 8001, Ollama on port 11434 and ACE Music Flash on port 23765.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


SETTINGS_FILE = "faw.env"
REPO_ROOT = Path(__file__).resolve().parents[2]


def settings_files() -> list[Path]:
    """The settings files read, lowest priority first: the repository's faw.env, then one
    in the current folder, or only FAW_SETTINGS_FILE when that is set."""
    given = os.environ.get("FAW_SETTINGS_FILE")
    if given:
        return [Path(given)]
    files = [REPO_ROOT / SETTINGS_FILE]
    here = Path.cwd() / SETTINGS_FILE
    if here.resolve() != files[0].resolve():
        files.append(here)
    return files


def read_settings_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines; blank lines and lines starting with # are skipped. Quotes around a
    value are removed. Keys may be written with or without the FAW_ prefix."""
    out: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (x.strip() for x in line.split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        key = key.upper()
        out[key if key.startswith("FAW_") else f"FAW_{key}"] = value
    return out


def file_settings() -> dict[str, str]:
    merged: dict[str, str] = {}
    for f in settings_files():
        merged.update(read_settings_file(f))
    return merged


def _env(name: str, default: str) -> str:
    """A setting: the environment variable FAW_<name>, else faw.env, else the default."""
    key = f"FAW_{name}"
    if key in os.environ:
        return os.environ[key]
    return file_settings().get(key, default)


def _flash_home() -> Path:
    home = _env("FLASH_HOME", "")
    return Path(home).resolve() if home else Path(_env("DATA_DIR", "./data")).resolve() / "flash"


def _dettato_home() -> Path:
    home = _env("DETTATO_HOME", "")
    return Path(home).resolve() if home else Path(_env("DATA_DIR", "./data")).resolve() / "dettato"


def _deformer_home() -> Path:
    home = _env("DEFORMER_HOME", "")
    return Path(home).resolve() if home else Path(_env("DATA_DIR", "./data")).resolve() / "deformer"


@dataclass(frozen=True)
class Settings:
    # Where project folders and the effect library live.
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "./data")).resolve())

    # "mock" uses synthetic audio and a rule-based planner, so the app runs on any machine.
    # "real" calls ACE-Step 1.5 and the local language model.
    backend: str = field(default_factory=lambda: _env("BACKEND", "mock"))

    # ACE-Step 1.5 REST API server (started with `uv run acestep-api`).
    acestep_url: str = field(default_factory=lambda: _env("ACESTEP_URL", "http://127.0.0.1:8001"))
    acestep_api_key: str = field(default_factory=lambda: _env("ACESTEP_API_KEY", ""))
    # Model names as the ACE-Step server knows them (see GET /v1/models).
    acestep_base_model: str = field(default_factory=lambda: _env("ACESTEP_BASE_MODEL", "acestep-v15-base"))
    acestep_turbo_model: str = field(default_factory=lambda: _env("ACESTEP_TURBO_MODEL", "acestep-v15-turbo"))
    acestep_timeout_s: float = field(default_factory=lambda: float(_env("ACESTEP_TIMEOUT_S", "900")))
    # For `faw start`: the folder ACE-Step 1.5 was cloned into, the command that starts its
    # API server there, and the model it loads (ACESTEP_CONFIG_PATH).
    acestep_dir: str = field(default_factory=lambda: _env("ACESTEP_DIR", ""))
    acestep_start: str = field(default_factory=lambda: _env("ACESTEP_START", "uv run acestep-api"))
    acestep_config: str = field(default_factory=lambda: _env("ACESTEP_CONFIG", "acestep-v15-base"))
    # ACE-Step in C++ (acestep.cpp's ace-server, no Python). "auto" uses it once
    # FAW_ACESTEP_CPP_DIR holds ace-server and its models, else the Python server above;
    # "cpp" or "python" picks one. If the C++ server fails, the Python one is tried.
    acestep_engine: str = field(default_factory=lambda: _env("ACESTEP_ENGINE", "auto"))
    acestep_cpp_dir: str = field(default_factory=lambda: _env("ACESTEP_CPP_DIR", ""))
    acestep_cpp_models: str = field(default_factory=lambda: _env("ACESTEP_CPP_MODELS", ""))
    acestep_cpp_url: str = field(default_factory=lambda: _env("ACESTEP_CPP_URL", "http://127.0.0.1:8085"))
    # GGUF names (without .gguf) of the DiT models: base runs lego, extract and complete.
    acestep_cpp_base: str = field(default_factory=lambda: _env("ACESTEP_CPP_BASE", "acestep-v15-base-Q8_0"))
    acestep_cpp_turbo: str = field(default_factory=lambda: _env("ACESTEP_CPP_TURBO", "acestep-v15-turbo-Q8_0"))

    # Local language model for the arrangement planner.
    # provider "ollama" uses Ollama's native chat API (unloads the model after each call);
    # provider "openai" uses any OpenAI-style server such as llama.cpp's.
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama"))
    llm_url: str = field(default_factory=lambda: _env("LLM_URL", "http://127.0.0.1:11434"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-oss:20b"))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "300")))

    # ACE Music V1 Flash local service (Milestone 1b), started with `acemusic service start`.
    flash_url: str = field(default_factory=lambda: _env("FLASH_URL", "http://127.0.0.1:23765"))
    flash_timeout_s: float = field(default_factory=lambda: float(_env("FLASH_TIMEOUT_S", "2400")))
    # How 4-FAW runs Flash: "builtin" runs the models itself from the environment that
    # `faw flash setup` makes (no ACE Music app, no service); "service" talks to the
    # service above; "auto" uses the built-in engine once it is set up, else the service.
    flash_engine: str = field(default_factory=lambda: _env("FLASH_ENGINE", "auto"))
    # ACE Music Flash in C++ (acemusic.cpp, no Python): the folder holding
    # acemusic-generate(.exe), and its GGUF models (empty: that folder's models/).
    # FAW_FLASH_ENGINE=auto uses it first once both are there.
    acemusic_dir: str = field(default_factory=lambda: _env("ACEMUSIC_DIR", ""))
    acemusic_models: str = field(default_factory=lambda: _env("ACEMUSIC_MODELS", ""))
    # ACEMUSIC_DEVICE for the program, e.g. Vulkan0 or cpu (empty: its own choice, CUDA first).
    acemusic_device: str = field(default_factory=lambda: _env("ACEMUSIC_DEVICE", ""))
    # The built-in engine's home: its Python environment (venv/) and models (models/).
    flash_home: Path = field(default_factory=lambda: _flash_home())
    # The Python of the Flash environment; empty means flash_home/venv.
    flash_python: str = field(default_factory=lambda: _env("FLASH_PYTHON", ""))
    # The folder holding lm/, dit/ and decoder/; empty means flash_home/models.
    flash_models: str = field(default_factory=lambda: _env("FLASH_MODELS", ""))
    # Language-model runtime. "auto" picks the fastest one installed in the Flash environment
    # (vllm, else nanovllm when Triton is there, else transformers) and falls back to
    # transformers if the faster one fails. "transformers" runs anywhere PyTorch does.
    flash_lm_backend: str = field(default_factory=lambda: _env("FLASH_LM_BACKEND", "auto"))
    # Language-model weight precision for nanovllm or vllm: 4, 8 or 16 (empty: Flash's default).
    flash_bits: str = field(default_factory=lambda: _env("FLASH_BITS", ""))
    # Staged: the language model finishes and leaves the GPU before the DiT starts.
    flash_staged: bool = field(default_factory=lambda: _env("FLASH_STAGED", "1").lower() not in ("0", "false", "no"))

    # Guide renders (Milestone 1b): FluidSynth and a General MIDI SoundFont (.sf2).
    # Without them, a built-in synthesiser renders the guides.
    fluidsynth: str = field(default_factory=lambda: _env("FLUIDSYNTH", "fluidsynth"))
    soundfont: str = field(default_factory=lambda: _env("SOUNDFONT", ""))

    # Source separation through audio.cpp (Milestone 1c). audiocpp_cli is the path of
    # audio.cpp's command-line program (empty: look for audiocpp_cli on the PATH).
    audiocpp_cli: str = field(default_factory=lambda: _env("AUDIOCPP_CLI", ""))
    # cpu, cuda, vulkan, metal or best.
    audiocpp_backend: str = field(default_factory=lambda: _env("AUDIOCPP_BACKEND", "best"))
    # Extra arguments added to every audio.cpp call, e.g. "--session-option mel_band_roformer.num_overlap=2".
    audiocpp_args: str = field(default_factory=lambda: _env("AUDIOCPP_ARGS", ""))
    # The vocal separator: a model folder or .gguf file for audio.cpp (empty: not used).
    vocal_separator_model: str = field(default_factory=lambda: _env("VOCAL_SEPARATOR_MODEL", ""))
    vocal_separator_family: str = field(default_factory=lambda: _env("VOCAL_SEPARATOR_FAMILY", "mel_band_roformer"))
    # An optional multi-stem separator (HTDemucs) used as one more way to cut stems.
    stem_separator_model: str = field(default_factory=lambda: _env("STEM_SEPARATOR_MODEL", ""))
    stem_separator_family: str = field(default_factory=lambda: _env("STEM_SEPARATOR_FAMILY", "htdemucs"))

    # DeFormer (experimental, CC BY-NC 4.0): a 12-stem separator in its own environment,
    # made by `faw deformer setup`. Used as the stem separator when
    # FAW_STEM_SEPARATOR_FAMILY=deformer (or `faw m1c --stem-separator deformer`).
    deformer_home: Path = field(default_factory=lambda: _deformer_home())
    deformer_checkpoint: str = field(default_factory=lambda: _env("DEFORMER_CHECKPOINT", ""))
    deformer_device: str = field(default_factory=lambda: _env("DEFORMER_DEVICE", "cuda"))

    # dettato (experimental): transcribes renders back to MIDI so Milestone 1c can say how
    # closely each one followed the MIDI master. Its own environment (dettato_home/venv,
    # or dettato_python for one you already have) and weights (dettato_home/weights).
    dettato_home: Path = field(default_factory=lambda: _dettato_home())
    dettato_python: str = field(default_factory=lambda: _env("DETTATO_PYTHON", ""))
    dettato_device: str = field(default_factory=lambda: _env("DETTATO_DEVICE", "cuda"))
    # "dettato" turns the render check on for every Milestone 1c run (experimental projects).
    render_check: str = field(default_factory=lambda: _env("RENDER_CHECK", ""))
    # Milestone 1c options (1/yes/true/on to switch on): the chord heard in each bar
    # against the score, and moving Flash's song so its first beat meets the score's.
    chord_check: bool = field(default_factory=lambda: _env("CHORD_CHECK", "").strip().lower() in ("1", "yes", "true", "on"))
    align_first_beat: bool = field(default_factory=lambda: _env("ALIGN_FIRST_BEAT", "").strip().lower() in ("1", "yes", "true", "on"))
    first_beat_max_s: float = field(default_factory=lambda: float(_env("FIRST_BEAT_MAX_S", "2.0")))

    sample_rate: int = 48000

    def acemusic_models_path(self) -> Path:
        if self.acemusic_models:
            return Path(self.acemusic_models)
        return Path(self.acemusic_dir) / "models" if self.acemusic_dir else self.data_dir / "acemusic" / "models"

    def acestep_cpp_models_path(self) -> Path:
        if self.acestep_cpp_models:
            return Path(self.acestep_cpp_models)
        return Path(self.acestep_cpp_dir) / "models" if self.acestep_cpp_dir else self.data_dir / "acestep-cpp" / "models"

    def flash_python_path(self) -> Path:
        if self.flash_python:
            return Path(self.flash_python)
        venv = self.flash_home / "venv"
        return venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"

    def flash_models_path(self) -> Path:
        return Path(self.flash_models).resolve() if self.flash_models else self.flash_home / "models"

    def deformer_python_path(self) -> Path:
        venv = self.deformer_home / "venv"
        return venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"

    def dettato_python_path(self) -> Path:
        if self.dettato_python:
            return Path(self.dettato_python)
        venv = self.dettato_home / "venv"
        return venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"

    def deformer_checkpoint_path(self) -> Path:
        return Path(self.deformer_checkpoint) if self.deformer_checkpoint else self.deformer_home / "checkpoints" / "deformer_m.pt"


def get_settings() -> Settings:
    return Settings()
