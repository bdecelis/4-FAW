"""Music model adapters."""

from __future__ import annotations

from ..config import Settings
from .base import ACE_TRACKS, GenRequest, GenResult, MusicModel
from .mock import MockModel


def get_music_model(settings: Settings) -> MusicModel:
    if settings.backend == "real":
        from .acestep_api import AceStepModel

        return AceStepModel(settings)
    return MockModel()


__all__ = ["ACE_TRACKS", "GenRequest", "GenResult", "MusicModel", "MockModel", "get_music_model"]
