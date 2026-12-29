"""Checks on the published results. These read committed files, never the dataset."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "experiments"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def results():
    return json.loads((RESULTS / "test_results.json").read_text(encoding="utf-8"))


def test_dashboard_matches_saved_results(results):
    eda, graph = (
        json.loads((ROOT / "reports" / "eda" / name).read_text(encoding="utf-8"))
        for name in ("summary.json", "synthetic_graph.json")
    )
    data = load(ROOT / "dashboard" / "build.py").dashboard_data(results, eda, graph)
    page = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert json.dumps(data, separators=(",", ":")).replace("</", "<\\/") in page
    assert len(data["models"]) == len(results["models"])


def test_every_model_was_scored_on_the_same_transactions(results):
    test_set = results["test_set"]
    assert test_set["labelled"] == 16_670  # Counted in Phase 01, before any modelling.
    for name, model in results["models"].items():
        if name != "dummy":
            assert sum(model["confusion_mean"].values()) == pytest.approx(16_670, abs=0.01)


def test_baseline_was_selected_on_validation_only(results):
    frozen = json.loads((RESULTS / "frozen.json").read_text(encoding="utf-8"))

    def validation_ap(name):
        runs = frozen[name]["runs"]
        return sum(run["validation"]["average_precision"] for run in runs) / len(runs)

    baselines = [name for name in frozen if name.startswith("A/")]
    assert results["selected_on_validation"]["baseline"] == max(baselines, key=validation_ap)


def test_reliable_gain_follows_the_protocol(results):
    for row in results["comparisons"].values():
        expected = row["ci95"][0] > 0 and row["smallest_difference_leaving_one_step_out"] > 0
        assert row["reliable_gain"] == expected


def test_dashboard_refuses_a_real_transaction_graph(results):
    with pytest.raises(ValueError, match="synthetic"):
        load(ROOT / "dashboard" / "build.py").dashboard_data(results, {}, {"nodes": []})
