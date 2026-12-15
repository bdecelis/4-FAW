import csv
import json

from faw.experiments import M1Options, M1Runner
from faw.models.mock import MockModel
from faw.planner import Planner


def test_m1_runner_writes_report_and_projects(store, registry, mock_settings, tmp_path):
    runner = M1Runner(store, MockModel(), Planner(mock_settings), registry, tmp_path / "exp")
    report = runner.run(M1Options(bars=4))
    out = tmp_path / "exp" / report["output_folder"].split("/")[-1]
    assert (out / "report.md").exists()
    data = json.loads((out / "results.json").read_text())
    assert set(data["methods"]) == {"layered_lego", "layered_text", "fallback"}
    assert data["summary"]["objective_lean"] in data["methods"]
    # Every method has its own project that the app can open.
    ids = {p["id"] for p in store.list()}
    assert {m["project_id"] for m in data["methods"].values()} <= ids
    assert data["vocals"]["project_id"] in ids
    # Listening files exist.
    assert (out / "layered_lego" / "99-stems-mixed.wav").exists()
    assert (out / "fallback" / "00-generated-full-mix.wav").exists()
    assert (out / "vocals" / "06-route1-extracted-vocal.wav").exists()
    # The mock vocal follows the lyrics, so the test should detect it.
    lego = data["vocals"]["lego"]
    assert lego["distance_same_lyrics_same_seed"] == 0
    assert lego["lyrics_effect_ratio"] >= 3
    rows = list(csv.reader(open(out / "listening-sheet.csv", encoding="utf-8")))
    assert rows[0][0] == "method" and len(rows) > 10


def test_m1_runner_without_vocals(store, registry, mock_settings, tmp_path):
    runner = M1Runner(store, MockModel(), Planner(mock_settings), registry, tmp_path / "exp")
    report = runner.run(M1Options(bars=4, methods=("layered_lego",), vocals=False))
    assert report["vocals"] is None and list(report["methods"]) == ["layered_lego"]
