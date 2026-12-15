"""Non-ASCII text in prompts must not break anything on Windows.

Windows uses a legacy code page (cp1252) for files and redirected output
unless told otherwise, and characters such as the non-breaking hyphen
U+2011 have no place in it. These tests force that behaviour on any OS.
"""

import io
import json
import os
import subprocess
import sys

from faw import experiments
from faw.experiments import M1Options, M1Runner
from faw.models.mock import MockModel
from faw.planner import Planner

DESCRIPTION = "fast‑paced numetal — distorted guitars, café ♫"


def _force_cp1252_defaults(monkeypatch):
    """Make every text read or write that doesn't name an encoding use cp1252, as Windows does."""
    real_text_encoding = io.text_encoding
    monkeypatch.setattr(io, "text_encoding", lambda enc, stacklevel=2: enc or "cp1252")
    real_open = open

    def cp1252_open(file, mode="r", *args, **kwargs):
        if "b" not in mode and "encoding" not in kwargs and not args[1:2]:
            kwargs["encoding"] = "cp1252"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(experiments, "open", cp1252_open, raising=False)
    return real_text_encoding


def test_m1_report_with_non_ascii_description(store, registry, mock_settings, tmp_path, monkeypatch):
    _force_cp1252_defaults(monkeypatch)
    lyrics = "la‑la — café"
    runner = M1Runner(store, MockModel(), Planner(mock_settings), registry, tmp_path / "exp")
    report = runner.run(
        M1Options(description=DESCRIPTION, bars=4, methods=("layered_lego",), lyrics_a=lyrics, lyrics_b=lyrics + " b")
    )
    out = tmp_path / "exp" / report["output_folder"].split("/")[-1]
    assert DESCRIPTION in (out / "report.md").read_bytes().decode("utf-8")
    assert json.loads((out / "results.json").read_bytes().decode("utf-8"))
    assert (out / "listening-sheet.csv").read_bytes().decode("utf-8")


def _run_cli(args, tmp_path):
    env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0", FAW_BACKEND="mock", FAW_DATA_DIR=str(tmp_path))
    return subprocess.run(
        [sys.executable, "-m", "faw.cli", *args], env=env, capture_output=True, timeout=300
    )


def test_cli_prints_non_ascii_on_a_cp1252_console(tmp_path):
    result = _run_cli(["plan", DESCRIPTION, "--bars", "4"], tmp_path)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")


def test_cli_m1_with_non_ascii_description(tmp_path):
    result = _run_cli(
        ["m1", "--description", DESCRIPTION, "--bars", "4", "--methods", "layered_lego", "--no-vocals"], tmp_path
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
