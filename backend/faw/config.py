"""Settings, read from environment variables (all prefixed FAW_).

Defaults suit a single local machine: the backend on port 8000, the ACE-Step 1.5
API server on port 8001, Ollama on port 11434 and ACE Music Flash on port 23765.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"FAW_{name}", default)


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

    # Local language model for the arrangement planner.
    # provider "ollama" uses Ollama's native chat API (unloads the model after each call);
    # provider "openai" uses any OpenAI-style server such as llama.cpp's.
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama"))
    llm_url: str = field(default_factory=lambda: _env("LLM_URL", "http://127.0.0.1:11434"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-oss:20b"))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "300")))

    # ACE Music V1 Flash local service (Milestone 1b), started with `acemusic service start`.
    flash_url: str = field(default_factory=lambda: _env("FLASH_URL", "http://127.0.0.1:23765"))
    flash_timeout_s: float = field(default_factory=lambda: float(_env("FLASH_TIMEOUT_S", "900")))

    # Guide renders (Milestone 1b): FluidSynth and a General MIDI SoundFont (.sf2).
    # Without them, a built-in synthesiser renders the guides.
    fluidsynth: str = field(default_factory=lambda: _env("FLUIDSYNTH", "fluidsynth"))
    soundfont: str = field(default_factory=lambda: _env("SOUNDFONT", ""))

    sample_rate: int = 48000


def get_settings() -> Settings:
    return Settings()
