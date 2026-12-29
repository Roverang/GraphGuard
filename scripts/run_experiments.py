"""Run the model comparison in three stages.

    python scripts/run_experiments.py tune     # choose settings on validation data
    python scripts/run_experiments.py freeze   # train final models and fix thresholds
    python scripts/run_experiments.py test     # score the test period once

Finished work is saved after each model, so an interrupted run continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import tomllib
from functools import cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer

from graphguard.analysis.graph import induced_edges
from graphguard.evaluation import metrics
from graphguard.features.ancestry import ancestry_features
from graphguard.features.manifest import load_manifest
from graphguard.models import gnn, tabular
from graphguard.preprocessing.load import LEAKY_REFERENCE, load_edges, load_partition
from graphguard.preprocessing.split import Partition
from graphguard.resources import peak_memory_mb

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "reports" / "experiments"
SETTINGS = tomllib.loads((ROOT / "configs" / "evaluation.toml").read_text(encoding="utf-8"))
SEEDS = SETTINGS["final_runs"]["seeds"]
KEYS = ["tx_id", "time_step", "label"]

FAMILIES = ("logistic_regression", "random_forest", "gradient_boosting")
# Feature sets: A = own features, B = A + ancestry features, B2 = A + supplied parent statistics.
TUNED = [f"{arm}/{family}" for arm in ("A", "B", "B2") for family in FAMILIES]
TUNED += ["C/graphsage"]
# These reuse settings tuned elsewhere: the two GNN controls from C, the leaky reference from A.
BORROWED = {
    "C0/no_edges": "C/graphsage",
    "Cx/shuffled_edges": "C/graphsage",
    "L/random_forest": "A/random_forest",
    "L/gradient_boosting": "A/gradient_boosting",
}


def save_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@cache
def manifest():
    return load_manifest(ROOT / "configs" / "elliptic_features.toml")


@cache
def partition(part: Partition) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """All transactions in a partition, including unlabelled ones, with edge positions."""
    final = part is Partition.TEST
    data = load_partition(PROCESSED, manifest(), part, labelled_only=False, final_evaluation=final)
    edges = load_edges(PROCESSED, part, final_evaluation=final)
    index = pd.Index(data["tx_id"])
    return data, index.get_indexer(edges["source"]), index.get_indexer(edges["target"])


@cache
def table(arm: str, part: Partition) -> tuple[pd.DataFrame, np.ndarray]:
    """Features and labels of labelled transactions for one feature set."""
    data, source, target = partition(part)
    features = data.drop(columns=KEYS)
    if arm == "B":
        features = features.join(ancestry_features(features, source, target))
    elif arm in ("B2", "L"):
        use = "separate" if arm == "B2" else LEAKY_REFERENCE
        other = load_partition(
            PROCESSED,
            manifest(),
            part,
            use=use,
            labelled_only=False,
            final_evaluation=part is Partition.TEST,
        )
        if not other["tx_id"].equals(data["tx_id"]):
            raise ValueError("feature sets are in a different order")
        other = other.drop(columns=KEYS)
        features = features.join(other) if arm == "B2" else other
    labelled = (data["label"] != "unknown").to_numpy()
    positive = (data["label"] == "illicit").to_numpy()
    return features[labelled].reset_index(drop=True), positive[labelled]


@cache
def scaler() -> QuantileTransformer:
    """Fitted on training transactions only."""
    data, _, _ = partition(Partition.TRAIN)
    transform = QuantileTransformer(output_distribution="normal", random_state=0)
    return transform.fit(data.drop(columns=KEYS))


@cache
def graph(part: Partition, shuffled: bool = False) -> gnn.GraphData:
    data, source, target = partition(part)
    if shuffled:
        # Keep every degree and time step, but break the link between real parents and children.
        rng = np.random.default_rng(0)
        steps = data["time_step"].to_numpy()[source]
        source = source.copy()
        for step in np.unique(steps):
            rows = np.flatnonzero(steps == step)
            source[rows] = source[rng.permutation(rows)]
    labelled = (data["label"] != "unknown").to_numpy()
    keep = gnn.relevant_nodes(labelled, source, target, gnn.MAX_LAYERS)
    source, target = induced_edges(keep, source, target)
    labels = data.loc[keep, "label"].reset_index(drop=True)
    features = scaler().transform(data.loc[keep].drop(columns=KEYS))
    return gnn.make_graph(features, source, target, labels != "unknown", labels == "illicit")


def fit_and_score(name: str, settings: dict, seed: int):
    """Train one model and return it with its validation scores."""
    arm, family = name.split("/")
    if arm.startswith("C"):
        shuffled = arm == "Cx"
        validation = graph(Partition.VALIDATION, shuffled)
        model, epochs = gnn.train(
            settings, graph(Partition.TRAIN, shuffled), validation, arm != "C0", seed
        )
        return model, gnn.predict(model, validation), {"epochs": epochs}
    features, positive = table(arm, Partition.TRAIN)
    model = tabular.build(family, settings, seed).fit(features, positive)
    scores = tabular.score(model, table(arm, Partition.VALIDATION)[0])
    return model, scores, {}


def tune(names: list[str]) -> None:
    truth = table("A", Partition.VALIDATION)[1]
    trials, seed = SETTINGS["tuning"]["trials_per_model_family"], SETTINGS["tuning"]["seed"]
    for name in names:
        path = RESULTS / "tuning" / f"{name.replace('/', '_')}.json"
        if path.exists():
            continue
        family = name.split("/")[1]
        is_gnn = name.startswith("C")
        options = (
            gnn.sample_settings(trials, seed)
            if is_gnn
            else tabular.sample_settings(family, trials, seed)
        )
        started, results = time.perf_counter(), []
        for settings in options:
            _, scores, extra = fit_and_score(name, settings, seed)
            ap = metrics.average_precision_score(truth, scores)
            results.append({"validation_ap": float(ap), "settings": settings, **extra})
        results.sort(key=lambda row: -row["validation_ap"])
        seconds = round(time.perf_counter() - started, 1)
        save_json(path, {"model": name, "seconds": seconds, "trials": results})
        print(
            f"{name}: best validation AP {results[0]['validation_ap']:.4f} in {seconds}s",
            flush=True,
        )


def best_settings(name: str) -> dict:
    source = BORROWED.get(name, name)
    settings = read_json(RESULTS / "tuning" / f"{source.replace('/', '_')}.json")["trials"][0]
    settings = settings["settings"]
    if isinstance(settings.get("class_weight"), dict):  # JSON turns the class keys into text
        settings["class_weight"] = {int(k): v for k, v in settings["class_weight"].items()}
    return settings


def model_path(name: str, seed: int) -> Path:
    return MODELS / f"{name.replace('/', '_')}_{seed}.{'pt' if name.startswith('C') else 'joblib'}"


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze() -> None:
    """Train every final model, choose its threshold on validation data and record checksums."""
    MODELS.mkdir(exist_ok=True)
    truth = table("A", Partition.VALIDATION)[1]
    path = RESULTS / "frozen.json"
    frozen = read_json(path) if path.exists() else {}
    if "dummy" not in frozen:
        prior = float(table("A", Partition.TRAIN)[1].mean())
        frozen["dummy"] = {"constant_score": prior, "runs": []}
    for name in [*TUNED, *BORROWED]:
        if name in frozen:
            continue
        settings, runs = best_settings(name), []
        for seed in SEEDS[:1] if name.endswith("logistic_regression") else SEEDS:
            started = time.perf_counter()
            model, scores, extra = fit_and_score(name, settings, seed)
            file = model_path(name, seed)
            if name.startswith("C"):
                torch.save(model.state_dict(), file)
            else:
                joblib.dump(model, file, compress=3)
            threshold = metrics.best_f1_threshold(truth, scores)
            runs.append(
                {
                    "seed": seed,
                    "threshold": threshold,
                    "validation": metrics.evaluate(truth, scores, threshold),
                    "seconds": round(time.perf_counter() - started, 1),
                    "sha256": checksum(file),
                    **extra,
                }
            )
        frozen[name] = {"settings": settings, "runs": runs}
        save_json(path, frozen)
        mean = np.mean([run["validation"]["average_precision"] for run in runs])
        print(f"{name}: mean validation AP {mean:.4f}", flush=True)


def test_scores(name: str, frozen: dict) -> list[np.ndarray]:
    arm = name.split("/")[0]
    scores = []
    for run in frozen["runs"]:
        file = model_path(name, run["seed"])
        if checksum(file) != run["sha256"]:
            raise ValueError(f"{file.name} changed after it was frozen")
        if arm.startswith("C"):
            data = graph(Partition.TEST, arm == "Cx")
            model = gnn.build(data.features.shape[1], frozen["settings"], arm != "C0")
            model.load_state_dict(torch.load(file, weights_only=True))
            scores.append(gnn.predict(model, data))
        else:
            model = joblib.load(file)
            scores.append(tabular.score(model, table(arm, Partition.TEST)[0]))
    return scores


def test() -> None:
    """Score every frozen model on the same test transactions and save the scores."""
    output = PROCESSED / "test_scores.parquet"
    if output.exists():
        raise SystemExit(f"{output.name} exists: the test period has already been scored")
    frozen = read_json(RESULTS / "frozen.json")
    data, _, _ = partition(Partition.TEST)
    columns = {"dummy/0": np.full(len(table("A", Partition.TEST)[1]), 0.0)}
    columns["dummy/0"] += frozen["dummy"]["constant_score"]
    for name, entry in frozen.items():
        for run, scores in zip(entry["runs"], test_scores(name, entry), strict=True):
            columns[f"{name}/{run['seed']}"] = scores
        print(f"scored {name}", flush=True)
    labelled = data.loc[data["label"] != "unknown", KEYS].reset_index(drop=True)
    pd.concat([labelled, pd.DataFrame(columns)], axis=1).to_parquet(output, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["tune", "freeze", "test"])
    parser.add_argument("--only", nargs="+", choices=TUNED, default=TUNED, help="for tune")
    args = parser.parse_args()
    torch.set_num_threads(tabular.JOBS)
    if args.stage == "tune":
        tune(args.only)
    else:
        {"freeze": freeze, "test": test}[args.stage]()
    print(json.dumps(peak_memory_mb()))


if __name__ == "__main__":
    main()
