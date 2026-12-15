"""Interface every music model adapter implements.

Task names follow ACE-Step 1.5: text2music, cover, repaint, lego, extract, complete.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

from ..project_store import Grid

# Track names ACE-Step's lego and extract tasks understand.
ACE_TRACKS = (
    "vocals",
    "backing_vocals",
    "drums",
    "bass",
    "guitar",
    "keyboard",
    "percussion",
    "strings",
    "synth",
    "fx",
    "brass",
    "woodwinds",
)

# Instruction templates, as in ACE-Step 1.5's acestep/constants.py (TASK_INSTRUCTIONS).
INSTRUCTIONS = {
    "text2music": "Fill the audio semantic mask based on the given conditions:",
    "repaint": "Repaint the mask area based on the given conditions:",
    "cover": "Generate audio semantic tokens based on the given conditions:",
    "extract": "Extract the {track} track from the audio:",
    "lego": "Generate the {track} track based on the audio context:",
    "complete": "Complete the input track with {track}:",
}

TASKS = tuple(INSTRUCTIONS)

Progress = Callable[[float, str], None]


def instruction_for(task: str, track: str | None = None) -> str:
    template = INSTRUCTIONS[task]
    if "{track}" in template:
        if not track:
            raise ValueError(f"The {task} task needs a track name")
        return template.format(track=track)
    return template


@dataclass
class GenRequest:
    task: str
    caption: str
    grid: Grid
    track: str | None = None
    src_audio: np.ndarray | None = None
    lyrics: str = ""
    seed: int | None = None
    cover_strength: float = 1.0
    repaint_s: tuple[float, float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"Unknown task {self.task!r}")
        if self.track is not None and self.track not in ACE_TRACKS:
            raise ValueError(f"Unknown track name {self.track!r}; use one of {', '.join(ACE_TRACKS)}")
        if self.task in ("lego", "extract", "cover", "repaint", "complete") and self.src_audio is None:
            raise ValueError(f"The {self.task} task needs source audio")

    @property
    def instruction(self) -> str:
        return instruction_for(self.task, self.track)


@dataclass
class GenResult:
    audio: np.ndarray
    seed: int
    model_id: str
    settings: dict[str, Any]
    info: dict[str, Any] = field(default_factory=dict)


class MusicModel(Protocol):
    def model_id_for(self, task: str) -> str:
        """Registry id of the model that will run this task."""

    def generate(self, req: GenRequest, progress: Progress | None = None) -> GenResult: ...

    def check(self) -> dict[str, Any]:
        """Report whether the model is reachable, for `faw check` and /api/health."""
