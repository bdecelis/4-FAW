import numpy as np

from faw import analysis
from tests.conftest import click_track


def test_on_grid_clicks_line_up(grid):
    rep = analysis.grid_alignment(click_track(grid), grid)
    assert rep["onsets"] > 20
    assert rep["pct_within_25ms"] >= 95


def test_shifted_clicks_are_off_grid(grid):
    # A 16th at 120 BPM is 125 ms; 50 ms late is clearly off the grid.
    rep = analysis.grid_alignment(click_track(grid, offset_s=0.05), grid)
    assert rep["pct_within_25ms"] <= 10


def test_tempo_estimate(grid):
    est = analysis.tempo_estimate(click_track(grid, step_beats=1.0), grid.sample_rate)
    assert analysis.tempo_matches(est, 120)


def test_similarity_and_distance(grid):
    a = click_track(grid)
    noise = np.random.default_rng(1).standard_normal(a.shape).astype(np.float32) * 0.1
    assert analysis.similarity(a, a, grid.sample_rate) > 0.99
    assert analysis.spectral_distance(a, a, grid.sample_rate) == 0
    assert analysis.spectral_distance(a, noise, grid.sample_rate) > 0.5


def test_level_reports_silence(grid):
    rep = analysis.level(np.zeros((grid.length, 2)), grid.sample_rate)
    assert rep["silent_pct"] == 100.0
