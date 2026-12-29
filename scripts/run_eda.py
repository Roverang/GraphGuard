"""Regenerate the exploratory analysis from training data only (time steps 1-29).

Usage: python scripts/run_eda.py
Writes reports/eda/summary.json, reports/eda/figures/*.png and reports/EDA_REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from graphguard.analysis import features as feature_stats
from graphguard.analysis import graph as graph_stats
from graphguard.analysis import plots
from graphguard.features.manifest import load_manifest
from graphguard.preprocessing.load import load_edges, load_partition
from graphguard.preprocessing.split import TIME_STEPS, Partition
from graphguard.resources import peak_memory_mb

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("eda_report_template.md")
SEED = 0
SAMPLE_SIZE = 120
EARLY_STEPS = range(1, 16)  # The rest of training (16-29) is the later period.

# Meanings recovered by Safar et al. (2026), not published by Elliptic.
NAMES = {
    "f2": "Transaction volume",
    "f3": "Fee",
    "f5": "Inputs",
    "f6": "Outputs",
    "f7": "Unique input addresses",
    "f9": "Input value, min",
    "f10": "Input value, max",
    "f11": "Input value, std",
    "f12": "Input value, mean",
    "f13": "Input value-order Pearson",
    "f14": "Input value-order Spearman",
    "f15": "Unique output addresses",
    "f17": "Output value, min",
    "f18": "Output value, max",
    "f19": "Output value, std",
    "f20": "Output value, mean",
    "f21": "Output value-order Pearson",
    "f22": "Output value-order Spearman",
}


def tidy(value):
    """Round floats so the JSON is stable, and replace infinity, which JSON cannot hold."""
    if isinstance(value, dict):
        return {str(key): tidy(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [tidy(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return "infinite" if math.isinf(value) else float(f"{value:.6g}")
    return value


def analyse_labels(data: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    steps = pd.crosstab(data["time_step"], data["label"])
    steps["labelled"] = steps["licit"] + steps["illicit"]
    steps["transactions"] = steps["labelled"] + steps["unknown"]
    steps["labelled_share"] = steps["labelled"] / steps["transactions"]
    steps["illicit_share_of_labelled"] = steps["illicit"] / steps["labelled"]
    steps.columns.name = None

    totals = steps[["transactions", "licit", "illicit", "unknown", "labelled"]].sum()
    counts = {name: int(value) for name, value in totals.items()}
    summary = {
        "counts": counts,
        "labelled_share": counts["labelled"] / counts["transactions"],
        "illicit_share_of_labelled": counts["illicit"] / counts["labelled"],
        "licit_per_illicit": counts["licit"] / counts["illicit"],
        "steps_with_under_20_illicit": steps.index[steps["illicit"] < 20].tolist(),
        "per_step": steps.reset_index().to_dict("records"),
    }
    for column in ("transactions", "labelled_share", "illicit_share_of_labelled"):
        summary[f"{column}_range"] = {
            "min": steps[column].min(),
            "min_step": steps[column].idxmin(),
            "max": steps[column].max(),
            "max_step": steps[column].idxmax(),
        }
    return summary, steps


def analyse_features(data: pd.DataFrame, columns: list[str]) -> tuple[dict, pd.DataFrame]:
    early = data["time_step"].isin(EARLY_STEPS).to_numpy()
    labelled = (data["label"] != "unknown").to_numpy()
    illicit = (data["label"] == "illicit").to_numpy()
    summaries = {}
    for name in columns:
        values = data[name].to_numpy()
        summary = feature_stats.summarise_feature(values)
        summary["ks_early_vs_late"] = feature_stats.ks_distance(values[early], values[~early])
        for label, rows in (("licit", labelled & ~illicit), ("illicit", illicit)):
            quartiles = np.quantile(values[rows], [0.25, 0.5, 0.75])
            summary[f"{label}_quartiles"] = quartiles.tolist()
        # How tightly illicit values are bounded, and how many licit ones fall in the same range.
        low, high = values[illicit].min(), values[illicit].max()
        licit_values = values[labelled & ~illicit]
        summary["illicit_distinct_values"] = len(np.unique(values[illicit]))
        summary["licit_share_within_illicit_range"] = float(
            ((licit_values >= low) & (licit_values <= high)).mean()
        )
        for suffix, rows in (
            ("auc", labelled),
            ("auc_early", labelled & early),
            ("auc_late", labelled & ~early),
        ):
            summary[suffix] = feature_stats.separation_auc(values[rows], illicit[rows])
        summaries[name] = summary
    separation = pd.DataFrame(summaries).T[["auc", "auc_early", "auc_late"]].astype(float)
    return summaries, separation


def analyse_graph(data: pd.DataFrame, edges: pd.DataFrame) -> tuple[dict, dict]:
    count = len(data)
    source, target = graph_stats.edge_positions(data["tx_id"], edges)
    incoming, outgoing = graph_stats.degrees(count, source, target)
    label = data["label"].to_numpy()
    step = data["time_step"].to_numpy()
    labelled, illicit = label != "unknown", label == "illicit"

    inner_source, inner_target = graph_stats.induced_edges(labelled, source, target)
    full = graph_stats.component_sizes(count, source, target)
    labelled_only = graph_stats.component_sizes(int(labelled.sum()), inner_source, inner_target)
    both = labelled[source] & labelled[target]

    mixing = graph_stats.label_mixing(illicit[source[both]], illicit[target[both]])
    expected = graph_stats.expected_homophily_within_groups(
        illicit[source[both]], illicit[target[both]], step[source[both]]
    )
    mixing["expected_homophily_within_steps"] = expected
    mixing["assortativity_within_steps"] = (mixing["observed_homophily"] - expected) / (
        1 - expected
    )

    labelled_parents = np.bincount(target[labelled[source]], minlength=count)
    parents = {
        name: {
            "no_parent_share": float((incoming[rows] == 0).mean()),
            "labelled_parent_share": float((labelled_parents[rows] > 0).mean()),
        }
        for name, rows in (
            ("all", np.ones(count, dtype=bool)),
            ("licit", label == "licit"),
            ("illicit", illicit),
            ("unknown", ~labelled),
        )
    }

    def degree_summary(values: np.ndarray) -> dict:
        return {
            "mean": values.mean(),
            "median": np.median(values),
            "p99": np.quantile(values, 0.99),
            "max": values.max(),
            "zero_share": (values == 0).mean(),
        }

    per_step = []
    for value in np.unique(step):
        nodes = int((step == value).sum())
        links = int((step[source] == value).sum())
        per_step.append(
            {
                "time_step": value,
                "nodes": nodes,
                "edges": links,
                "density": graph_stats.density(nodes, links),
            }
        )
    densities = [row["density"] for row in per_step]
    summary = {
        "nodes": count,
        "edges": len(edges),
        "density_across_steps": {"min": min(densities), "max": max(densities)},
        "in_degree": degree_summary(incoming),
        "out_degree": degree_summary(outgoing),
        "isolated_nodes": int(((incoming + outgoing) == 0).sum()),
        "components": {
            "count": len(full),
            "smallest": full.min(),
            "largest": full.max(),
        },
        "labelled_only_components": {
            "count": len(labelled_only),
            "largest": labelled_only.max(),
            "isolated_nodes": int((labelled_only == 1).sum()),
            "isolated_share": (labelled_only == 1).sum() / labelled.sum(),
        },
        "edges_by_labelled_ends": {
            "both": int(both.sum()),
            "one": int((labelled[source] ^ labelled[target]).sum()),
            "none": int((~labelled[source] & ~labelled[target]).sum()),
            "both_share": both.mean(),
        },
        "label_mixing": mixing,
        "parents": parents,
        "per_step": per_step,
    }

    rng = np.random.default_rng(SEED)
    start = int(rng.choice(np.flatnonzero(illicit)))
    chosen = graph_stats.snowball_sample(start, count, source, target, SAMPLE_SIZE, SEED)
    keep = np.isin(np.arange(count), chosen)
    sample_source, sample_target = graph_stats.induced_edges(keep, source, target)
    drawing = {
        "degrees": (incoming, outgoing),
        "components": (full, labelled_only),
        "sample": (label[keep].tolist(), sample_source, sample_target, int(step[start])),
    }
    return summary, drawing


def markdown_table(headers: list[str], rows: list[list]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def report_tables(summary: dict) -> dict[str, str]:
    features = summary["features"]["primary"]
    correlation = summary["features"]["correlation"]

    def number(value) -> str:
        return value if isinstance(value, str) else f"{value:,.1f}"

    return {
        "few_illicit_steps": ", ".join(map(str, summary["labels"]["steps_with_under_20_illicit"])),
        "steps": markdown_table(
            ["Step", "Transactions", "Licit", "Illicit", "Labelled share", "Illicit share"],
            [
                [
                    row["time_step"],
                    f"{row['transactions']:,}",
                    f"{row['licit']:,}",
                    f"{row['illicit']:,}",
                    f"{row['labelled_share']:.1%}",
                    f"{row['illicit_share_of_labelled']:.1%}",
                ]
                for row in summary["labels"]["per_step"]
            ],
        ),
        "features": markdown_table(
            [
                "Feature",
                "Meaning [1]",
                "Median",
                "99th pct",
                "Max",
                "Skew",
                "Top value",
                "Outliers",
            ],
            [
                [
                    name,
                    NAMES[name],
                    f"{row['median']:.3f}",
                    f"{row['p99']:.2f}",
                    f"{row['max']:.1f}",
                    f"{row['skewness']:.1f}",
                    f"{row['most_common_value_share']:.1%}",
                    "n/a"
                    if row["iqr_outlier_share"] is None
                    else f"{row['iqr_outlier_share']:.1%}",
                ]
                for name, row in features.items()
            ],
        ),
        "separation": markdown_table(
            ["Feature", "Meaning [1]", "AUC", "AUC 1-15", "AUC 16-29", "Shift (KS)", "VIF"],
            [
                [
                    name,
                    NAMES[name],
                    f"{row['auc']:.3f}",
                    f"{row['auc_early']:.3f}",
                    f"{row['auc_late']:.3f}",
                    f"{row['ks_early_vs_late']:.3f}",
                    number(correlation["variance_inflation"][name]),
                ]
                for name, row in sorted(
                    features.items(), key=lambda item: -abs(item[1]["auc"] - 0.5)
                )
            ],
        ),
        "pairs": markdown_table(
            ["Pair", "Spearman correlation"],
            [
                [f"{p['first']} and {p['second']}", f"{p['correlation']:.3f}"]
                for p in correlation["strong_spearman_pairs"]
            ],
        ),
    }


def run(processed: Path, reports: Path) -> dict:
    figures = reports / "eda" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(ROOT / "configs" / "elliptic_features.toml")
    data = load_partition(processed, manifest, Partition.TRAIN, labelled_only=False)
    primary = [f"f{i}" for i in manifest.allowed("primary")]

    labels, steps = analyse_labels(data)
    features, separation = analyse_features(data, primary)

    spearman = data[primary].rank().corr()
    labelled = data[data["label"] != "unknown"]
    correlation = {
        "strong_spearman_pairs": feature_stats.strong_pairs(spearman),
        "strong_pearson_pairs": feature_stats.strong_pairs(data[primary].corr()),
        "variance_inflation": feature_stats.variance_inflation(data[primary]),
    }
    twins = feature_stats.identical_rows(labelled[primary], labelled["label"] == "illicit")
    twins["conflicting_share"] = twins["rows_with_conflicting_labels"] / twins["rows"]
    plots.feature_distributions(
        labelled[primary],
        (labelled["label"] == "illicit").to_numpy(),
        NAMES,
        figures / "feature_distributions.png",
    )
    plots.separation_over_time(separation, NAMES, figures / "separation_over_time.png")
    plots.correlation_heatmap(spearman, NAMES, figures / "correlation_heatmap.png")
    plots.class_distribution(labels["counts"], figures / "class_distribution.png")
    plots.transactions_per_step(steps, figures / "transactions_per_step.png")
    plots.label_availability(steps, figures / "label_availability.png")

    data = data[["tx_id", "time_step", "label"]]
    graph, drawing = analyse_graph(data, load_edges(processed, Partition.TRAIN))
    plots.degree_distributions(*drawing["degrees"], figures / "degree_distributions.png")
    plots.component_sizes(*drawing["components"], figures / "component_sizes.png")
    sample_labels, source, target, step = drawing["sample"]
    layout = plots.graph_layout(len(sample_labels), source, target)
    plots.sampled_graph(*drawing["sample"], layout, SEED, figures / "sampled_graph.png")
    # For the dashboard: positions and labels only, with no transaction IDs or features.
    sample = {
        "time_step": step,
        "nodes": [
            {"x": round(float(layout[i][0]), 4), "y": round(float(layout[i][1]), 4), "label": label}
            for i, label in enumerate(sample_labels)
        ],
        "edges": np.stack([source, target], axis=1).tolist(),
    }
    text = json.dumps(sample) + "\n"
    (reports / "eda" / "sample_graph.json").write_text(text, encoding="utf-8", newline="\n")

    # Kept apart from the baseline: these are already graph features.
    other = load_partition(
        processed, manifest, Partition.TRAIN, use="separate", labelled_only=False
    )
    # Excluded time proxies are read here only to show the evidence for excluding them.
    proxies = [f"f{i}" for group in manifest.groups for i in group.time_proxies]
    steps = TIME_STEPS[Partition.TRAIN]
    evidence = pd.read_parquet(
        processed / "features.parquet",
        columns=["tx_id", *proxies],
        filters=[("time_step", ">=", steps.start), ("time_step", "<", steps.stop)],
    )
    other = other.merge(evidence, on="tx_id", validate="one_to_one")
    separate = sorted(
        [*(f"f{i}" for i in manifest.allowed("separate")), *proxies], key=lambda name: int(name[1:])
    )
    separate_summary, _ = analyse_features(other, separate)

    steps_used = TIME_STEPS[Partition.TRAIN]
    summary = tidy(
        {
            "scope": {
                "partition": "train",
                "first_time_step": steps_used.start,
                "last_time_step": steps_used.stop - 1,
                "seed": SEED,
                "sample_size": SAMPLE_SIZE,
            },
            "labels": labels,
            "features": {
                "primary": features,
                "correlation": correlation,
                "identical_labelled_rows": twins,
                "separate": separate_summary,
            },
            "graph": graph,
        }
    )
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (reports / "eda" / "summary.json").write_text(text, encoding="utf-8", newline="\n")
    if TEMPLATE.exists():
        report = TEMPLATE.read_text(encoding="utf-8").format(
            **summary, tables=report_tables(summary)
        )
        (reports / "EDA_REPORT.md").write_text(report, encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    started = time.perf_counter()
    run(args.processed, args.reports)
    print(json.dumps({"seconds": round(time.perf_counter() - started, 1), **peak_memory_mb()}))


if __name__ == "__main__":
    main()
