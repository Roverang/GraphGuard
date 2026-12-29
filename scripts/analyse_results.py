"""Turn frozen test scores into the final metrics, intervals and comparisons.

Usage: python scripts/analyse_results.py
Reads the scores saved by `run_experiments.py test`; it never trains or selects a model.
"""

from __future__ import annotations

import json
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from graphguard.evaluation import metrics
from graphguard.preprocessing.load import load_edges
from graphguard.preprocessing.split import Partition

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "experiments"
FINAL = tomllib.loads((ROOT / "configs" / "evaluation.toml").read_text(encoding="utf-8"))[
    "final_runs"
]
PERIODS = {"steps_35_42": (35, 42), "steps_43_49": (43, 49)}
METRICS = ("average_precision", "roc_auc", "precision", "recall", "f1")


def rounded(value):
    if isinstance(value, dict):
        return {str(k): rounded(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [rounded(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return round(value, 6) if isinstance(value, float) else value


def best_by_validation(frozen: dict, arm: str) -> str:
    """Pick the arm's model with the highest mean validation AP. Test results play no part."""
    names = [name for name in frozen if name.startswith(f"{arm}/")]
    return max(
        names,
        key=lambda n: np.mean([r["validation"]["average_precision"] for r in frozen[n]["runs"]]),
    )


def mean_ap(positive: np.ndarray, scores: list[np.ndarray], rows: np.ndarray) -> float | None:
    if not positive[rows].any() or positive[rows].all():
        return None
    return float(
        np.mean([metrics.average_precision_score(positive[rows], s[rows]) for s in scores])
    )


def main() -> None:
    frozen = json.loads((RESULTS / "frozen.json").read_text(encoding="utf-8"))
    data = pd.read_parquet(PROCESSED / "test_scores.parquet")
    positive = (data["label"] == "illicit").to_numpy()
    steps = data["time_step"].to_numpy()
    edges = load_edges(PROCESSED, Partition.TEST, final_evaluation=True)
    has_parent = data["tx_id"].isin(edges["target"]).to_numpy()
    periods = {name: (steps >= low) & (steps <= high) for name, (low, high) in PERIODS.items()}
    weights = metrics.bootstrap_weights(steps, FINAL["bootstrap_samples"], FINAL["bootstrap_seed"])

    scores, thresholds = {"dummy": [data["dummy/0"].to_numpy()]}, {}
    for name, entry in frozen.items():
        if entry["runs"]:
            scores[name] = [data[f"{name}/{run['seed']}"].to_numpy() for run in entry["runs"]]
            thresholds[name] = [run["threshold"] for run in entry["runs"]]

    models, boot = {}, {}
    for name, runs in scores.items():
        with ThreadPoolExecutor(4) as pool:
            samples = pool.map(
                lambda s: metrics.weighted_average_precision(positive, s, weights), runs
            )
            boot[name] = np.mean(list(samples), axis=0)
        models[name] = {
            "runs": len(runs),
            "average_precision": {
                "mean": mean_ap(positive, runs, np.ones(len(positive), dtype=bool)),
                "ci95": metrics.interval(boot[name], FINAL["confidence_level"]),
            },
            "by_period": {key: mean_ap(positive, runs, rows) for key, rows in periods.items()},
            "by_step": {int(s): mean_ap(positive, runs, steps == s) for s in np.unique(steps)},
            "with_parent": mean_ap(positive, runs, has_parent),
            "without_parent": mean_ap(positive, runs, ~has_parent),
        }
        if name in thresholds:
            pairs = list(zip(runs, thresholds[name], strict=True))
            results = [metrics.evaluate(positive, s, t) for s, t in pairs]
            for metric in METRICS:
                values = [r[metric] for r in results]
                models[name].setdefault(metric, {})["mean"] = np.mean(values)
                models[name][metric]["std"] = np.std(values, ddof=1) if len(values) > 1 else None
            models[name]["confusion_mean"] = {
                cell: np.mean([r[cell] for r in results]) for cell in ("tp", "fp", "fn", "tn")
            }
            models[name]["recall_by_period"] = {
                key: np.mean([(s >= t)[rows & positive].mean() for s, t in pairs])
                for key, rows in periods.items()
            }
            models[name]["validation_average_precision"] = np.mean(
                [r["validation"]["average_precision"] for r in frozen[name]["runs"]]
            )

    best_a = best_by_validation(frozen, "A")
    family = best_a.split("/")[1]
    leaky = f"L/{family}" if f"L/{family}" in scores else "L/random_forest"
    contrasts = {
        "graph_features_vs_baseline": (f"B/{family}", best_a),
        "supplied_parent_statistics_vs_baseline": (f"B2/{family}", best_a),
        "gnn_vs_baseline": ("C/graphsage", best_a),
        "gnn_vs_no_edges": ("C/graphsage", "C0/no_edges"),
        "gnn_vs_shuffled_edges": ("C/graphsage", "Cx/shuffled_edges"),
        "leaky_reference_vs_baseline": (leaky, "A/" + leaky.split("/")[1]),
    }
    for other in ("logistic_regression", "random_forest", "gradient_boosting"):
        if other != family:
            contrasts[f"graph_features_{other}"] = (f"B/{other}", f"A/{other}")

    comparisons = {}
    for key, (first, second) in contrasts.items():
        low, high = metrics.interval(boot[first] - boot[second], FINAL["confidence_level"])
        leave_one_out = {
            int(step): mean_ap(positive, scores[first], steps != step)
            - mean_ap(positive, scores[second], steps != step)
            for step in np.unique(steps)
        }
        comparisons[key] = {
            "first": first,
            "second": second,
            "ap_difference": models[first]["average_precision"]["mean"]
            - models[second]["average_precision"]["mean"],
            "ci95": [low, high],
            "smallest_difference_leaving_one_step_out": min(leave_one_out.values()),
            "reliable_gain": bool(low > 0 and min(leave_one_out.values()) > 0),
        }

    # Which illicit transactions are caught by which approach, by majority vote over seeds.
    caught = {
        label: np.mean([s >= t for s, t in zip(scores[n], thresholds[n], strict=True)], axis=0)
        > 0.5
        for label, n in (
            ("baseline", best_a),
            ("graph_features", f"B/{family}"),
            ("gnn", "C/graphsage"),
        )
    }
    stacked = np.stack(list(caught.values()))[:, positive]
    errors = {
        "illicit": int(positive.sum()),
        "missed_by_all_three": int((~stacked).all(axis=0).sum()),
        "caught_by_all_three": int(stacked.all(axis=0).sum()),
        "only_caught_by": {
            label: int((stacked[i] & ~np.delete(stacked, i, axis=0).any(axis=0)).sum())
            for i, label in enumerate(caught)
        },
        "missed_by_all_by_period": {
            key: int((~stacked).all(axis=0)[rows[positive]].sum()) for key, rows in periods.items()
        },
    }
    result = {
        "test_set": {
            "labelled": len(data),
            "illicit": int(positive.sum()),
            "illicit_share": positive.mean(),
            "with_parent_share": has_parent.mean(),
            "illicit_share_with_parent": positive[has_parent].mean(),
            "illicit_share_without_parent": positive[~has_parent].mean(),
            "by_step": {
                int(s): {
                    "labelled": int((steps == s).sum()),
                    "illicit": int(positive[steps == s].sum()),
                }
                for s in np.unique(steps)
            },
            "by_period": {
                key: {"labelled": int(rows.sum()), "illicit": int(positive[rows].sum())}
                for key, rows in periods.items()
            },
        },
        "selected_on_validation": {"baseline": best_a, "graph_features": f"B/{family}"},
        "models": models,
        "comparisons": comparisons,
        "errors": errors,
    }
    text = json.dumps(rounded(result), indent=2) + "\n"
    (RESULTS / "test_results.json").write_text(text, encoding="utf-8", newline="\n")
    for name, row in models.items():
        ap = row["average_precision"]
        print(f"{name:26} AP {ap['mean']:.3f} [{ap['ci95'][0]:.3f}, {ap['ci95'][1]:.3f}]")
    for key, row in comparisons.items():
        print(
            f"{key}: {row['ap_difference']:+.3f} {np.round(row['ci95'], 3)} {row['reliable_gain']}"
        )


if __name__ == "__main__":
    main()
