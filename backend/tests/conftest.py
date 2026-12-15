import numpy as np
import pytest

from faw.config import Settings
from faw.project_store import Grid, ProjectStore
from faw.registry import Registry


@pytest.fixture
def store(tmp_path):
    return ProjectStore(tmp_path)


@pytest.fixture
def registry():
    return Registry.load()


@pytest.fixture
def mock_settings(tmp_path):
    return Settings(data_dir=tmp_path, backend="mock")


@pytest.fixture
def grid():
    return Grid(bpm=120, beats_per_bar=4, bars=4, sample_rate=48000, key="A minor")


def click_track(grid: Grid, offset_s: float = 0.0, step_beats: float = 0.25) -> np.ndarray:
    rng = np.random.default_rng(0)
    x = np.zeros((grid.length, 2), np.float32)
    step = 60 / grid.bpm * step_beats
    for k in range(int(grid.duration_s / step)):
        i = int((k * step + offset_s) * grid.sample_rate)
        if i + 200 < len(x):
            x[i : i + 200] += rng.standard_normal((200, 1)).astype(np.float32) * 0.5
    return x
