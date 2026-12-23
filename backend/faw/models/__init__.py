"""Music model adapters."""

from __future__ import annotations

from ..config import Settings
from .base import ACE_TRACKS, GenRequest, GenResult, MusicModel
from .mock import MockModel


def get_music_model(settings: Settings) -> MusicModel:
    """ACE-Step: acestep.cpp's ace-server when it is set up (FAW_ACESTEP_ENGINE auto or
    cpp), with the Python server as its fallback; else the Python server."""
    if settings.backend != "real":
        return MockModel()
    from .acestep_api import AceStepModel

    engine = settings.acestep_engine.strip().lower() or "auto"
    if engine not in ("auto", "cpp", "python"):
        raise ValueError(f"FAW_ACESTEP_ENGINE must be auto, cpp or python, not {settings.acestep_engine!r}")
    if engine == "python":
        return AceStepModel(settings)
    from .acestep_cpp import AceStepCppModel, FallbackMusicModel, cpp_ready

    if engine == "cpp":
        return AceStepCppModel(settings)
    if cpp_ready(settings):
        return FallbackMusicModel(AceStepCppModel(settings), AceStepModel(settings))
    return AceStepModel(settings)


__all__ = ["ACE_TRACKS", "GenRequest", "GenResult", "MusicModel", "MockModel", "get_music_model"]
