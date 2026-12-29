"""Run the whole analysis on a synthetic dataset. The real data is never needed."""

import importlib.util
import tomllib
from pathlib import Path

import numpy as np

from graphguard.preprocessing.ingest import ingest
from graphguard.preprocessing.split import TIME_STEPS

from .test_ingest import make_zip

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("run_eda", ROOT / "scripts" / "run_eda.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_dataset(folder, later_label, later_value):
    """Twelve linked transactions per step. Only steps 30-49 depend on the arguments."""
    rng = np.random.default_rng(0)
    rows, edges, overrides = [], [], {}
    for step in range(1, 50):
        ids = [step * 100 + i for i in range(12)]
        for i, tx_id in enumerate(ids):
            code = ("1", "2", "2", "unknown")[i % 4] if step < 30 else later_label
            rows.append((tx_id, step, code))
            noise = rng.normal(size=165)
            values = noise if step < 30 else noise + later_value
            overrides[tx_id] = {f: repr(float(v)) for f, v in enumerate(values, start=2)}
        edges += list(zip(ids[:-1], ids[1:], strict=True))
    ingest(make_zip(folder / "data.zip", rows=rows, edges=edges, overrides=overrides), folder)
    return folder


def test_analysis_runs_and_ignores_later_periods(tmp_path, monkeypatch):
    script = load_script()
    first = synthetic_dataset(tmp_path / "first", "2", 0.0)
    summary = script.run(first, first / "reports")
    assert summary["labels"]["counts"]["transactions"] == 29 * 12
    assert summary["graph"]["edges"] == 29 * 11
    assert len(list((first / "reports" / "eda" / "figures").glob("*.png"))) == 9

    for name in ("feature_distributions", "correlation_heatmap", "synthetic_graph"):
        monkeypatch.setattr(script.plots, name, lambda *args: None)
    second = synthetic_dataset(tmp_path / "second", "1", 1000.0)
    script.run(second, second / "reports")
    for output in ("eda/summary.json", "EDA_REPORT.md"):
        assert (first / "reports" / output).read_bytes() == (
            second / "reports" / output
        ).read_bytes()


def test_evaluation_settings_match_the_code():
    settings = tomllib.loads((ROOT / "configs" / "evaluation.toml").read_text(encoding="utf-8"))
    split = {name: [steps.start, steps.stop - 1] for name, steps in TIME_STEPS.items()}
    assert settings["split"] == split
    assert settings["final_runs"]["seeds"] == list(range(10))
    assert settings["metrics"]["primary"] == "average_precision"
