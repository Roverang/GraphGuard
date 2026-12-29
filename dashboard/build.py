"""Build dashboard/index.html from saved results. Nothing is trained or recalculated.

Usage: python dashboard/build.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).parent

FAMILIES = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}
OWN, HISTORY, GNN, OTHER = (
    "Own features",
    "Own + graph features",
    "Graph neural network",
    "Reference",
)
GROUPS = [
    {"name": OWN, "colour": "blue"},
    {"name": HISTORY, "colour": "orange"},
    {"name": GNN, "colour": "aqua"},
    {"name": OTHER, "colour": "grey"},
]
QUESTIONS = {
    "graph_features_vs_baseline": "Do our graph features improve the best tabular baseline?",
    "supplied_parent_statistics_vs_baseline": "Do Elliptic's own parent statistics improve it?",
    "gnn_vs_baseline": "Does the graph neural network beat the best tabular baseline?",
    "gnn_vs_no_edges": "Does the network beat the same network without links?",
    "gnn_vs_shuffled_edges": "Do real links beat randomly shuffled links?",
}
LIMITS = [
    "The data has known leakage that cannot be fully removed. Released values were normalised "
    "using all time periods, including the test period.",
    "The same Bitcoin addresses can appear in training and test. These results do not show how "
    "well the models work on new entities.",
    "Labels were assigned by entity by the data provider and cannot be checked independently.",
    "The data covers Bitcoin in 2016 and 2017. It is not evidence about card fraud or today's "
    "transactions.",
    "The leaky reference uses features that contain future information. It shows how inflated "
    "results can look and is not a usable model.",
]


def describe(name: str) -> tuple[str, str]:
    """Readable label and group for a model."""
    special = {
        "dummy": ("Constant score", OTHER),
        "C/graphsage": ("GraphSAGE", GNN),
        "C0/no_edges": ("Same network, no links", OTHER),
        "Cx/shuffled_edges": ("GraphSAGE, shuffled links", OTHER),
    }
    if name in special:
        return special[name]
    arm, family = name.split("/")
    label = FAMILIES[family]
    return {
        "A": (label, OWN),
        "B": (f"{label} + graph features", HISTORY),
        "B2": (f"{label} + parent statistics", OTHER),
        "L": (f"{label}, leaky reference", OTHER),
    }[arm]


def dashboard_data(results: dict, eda: dict, graph: dict) -> dict:
    models = []
    for name, row in results["models"].items():
        label, group = describe(name)
        models.append(
            {
                "label": label,
                "group": group,
                "runs": row["runs"],
                "ci95": row["average_precision"]["ci95"],
                "early": row["by_period"]["steps_35_42"],
                "late": row["by_period"]["steps_43_49"],
                **{
                    metric: row[metric]["mean"] if metric in row else None
                    for metric in ("average_precision", "roc_auc", "precision", "recall", "f1")
                },
            }
        )
    if graph.get("synthetic") is not True:
        raise ValueError(
            "Only a synthetic graph may be published: the dataset licence forbids more"
        )
    test, chosen = results["test_set"], results["selected_on_validation"]
    baseline, with_graph = chosen["baseline"], chosen["graph_features"]
    steps = list(test["by_step"])

    def ap(name: str) -> float:
        return results["models"][name]["average_precision"]["mean"]

    comparisons = [
        {"question": question, **results["comparisons"][key]} for key, question in QUESTIONS.items()
    ]
    graph_gain, gnn_gain = comparisons[0], comparisons[2]
    if graph_gain["reliable_gain"] and gnn_gain["reliable_gain"]:
        verdict = "Yes, in this dataset. Both graph approaches reliably beat the best tabular model"
    elif graph_gain["reliable_gain"]:
        verdict = (
            "Partly. Simple graph features gave a reliable gain, but the neural network did not"
        )
    elif gnn_gain["reliable_gain"]:
        verdict = (
            "Partly. The graph neural network gave a reliable gain, but simple features did not"
        )
    elif graph_gain["ci95"][1] < 0 and gnn_gain["ci95"][1] < 0:
        verdict = "No, not in this test. Both graph approaches scored below the best tabular model"
    else:
        verdict = "Not reliably. Neither graph approach passed our test for a dependable gain"
    answer = (
        f"{verdict}. Average precision was {ap(baseline):.3f} for the baseline, "
        f"{ap(with_graph):.3f} with graph features and {ap('C/graphsage'):.3f} for GraphSAGE."
    )
    trio = [(baseline, "blue"), (with_graph, "orange"), ("C/graphsage", "aqua")]
    counts = eda["labels"]["counts"]
    return {
        "answer": answer,
        "tiles": [
            {"value": f"{test['labelled']:,}", "label": "labelled test transactions, all later"},
            {"value": f"{test['illicit_share']:.1%}", "label": "of them are illicit"},
            {"value": f"{counts['transactions']:,}", "label": "training transactions"},
            {
                "value": f"{eda['labels']['labelled_share']:.1%}",
                "label": "of training transactions have a label",
            },
        ],
        "illicit_share": test["illicit_share"],
        "groups": GROUPS,
        "models": models,
        "time": {
            "steps": steps,
            "illicit": [test["by_step"][step]["illicit"] for step in steps],
            "series": [
                {
                    "name": describe(name)[0],
                    "colour": colour,
                    "values": [results["models"][name]["by_step"][step] for step in steps],
                }
                for name, colour in trio
            ],
        },
        "comparisons": comparisons,
        "training": eda["labels"]["per_step"],
        "graph": graph,
        "limits": LIMITS,
    }


def main() -> None:
    def read(path: str) -> dict:
        return json.loads((ROOT / "reports" / path).read_text(encoding="utf-8"))

    data = dashboard_data(
        read("experiments/test_results.json"),
        read("eda/summary.json"),
        read("eda/synthetic_graph.json"),
    )
    template = (HERE / "template.html").read_text(encoding="utf-8")
    text = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = template.replace("/*DATA*/null", text)
    (HERE / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(data["answer"])


if __name__ == "__main__":
    main()
