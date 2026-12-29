"""Check the ingested files against the raw CSVs without using the ingestion code's parser.

Usage: python scripts/verify_ingestion.py ZIP
Exits with 1 if a check fails. No class statistics are computed for the test period.
"""

from __future__ import annotations

import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from graphguard.features.manifest import load_manifest
from graphguard.preprocessing.ingest import CLASSES, EDGES, FEATURES
from graphguard.preprocessing.load import load_partition
from graphguard.preprocessing.split import Partition

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

# Published on the Kaggle page and in the Elliptic++ README.
PUBLISHED = {
    "transactions": 203_769,
    "edges": 234_355,
    "illicit": 4_545,
    "licit": 42_019,
    "unknown": 157_205,
    "time steps": 49,
}


def component_count(ids: np.ndarray, edges: np.ndarray) -> int:
    parent = {int(i): int(i) for i in ids}

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for source, target in edges.tolist():
        parent[root(source)] = root(target)
    return sum(root(node) == node for node in parent)


def compare_features(archive: zipfile.ZipFile) -> tuple[bool, np.ndarray, np.ndarray]:
    """Compare every value, and return each column's whole-dataset mean and variance."""
    parquet = pq.ParquetFile(PROCESSED / "features.parquet")
    total = squares = 0.0
    rows = 0
    equal = True
    with archive.open(FEATURES) as raw:
        reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))
        for batch in parquet.iter_batches(batch_size=4096):
            stored = batch.to_pandas()
            lines = [next(reader) for _ in range(len(stored))]
            equal &= [int(line[0]) for line in lines] == stored["tx_id"].tolist()
            equal &= [int(line[1]) for line in lines] == stored["time_step"].tolist()
            original = np.array([line[2:] for line in lines], dtype=np.float64)
            equal &= np.array_equal(original, stored.iloc[:, 2:].to_numpy())
            total = total + original.sum(axis=0)
            squares = squares + (original**2).sum(axis=0)
            rows += len(original)
        equal &= next(reader, None) is None
    mean = total / rows
    return bool(equal), mean, squares / rows - mean**2


def main() -> int:
    nodes = pd.read_parquet(PROCESSED / "nodes.parquet")
    edges = pd.read_parquet(PROCESSED / "edges.parquet")
    results: list[tuple[str, bool, str]] = []

    labels = nodes["label"].value_counts()
    found = {
        "transactions": len(nodes),
        "edges": len(edges),
        **{name: int(labels[name]) for name in ("illicit", "licit", "unknown")},
        "time steps": nodes["time_step"].nunique(),
    }
    for name, expected in PUBLISHED.items():
        results.append((f"published {name}", found[name] == expected, f"{found[name]:,}"))

    with zipfile.ZipFile(sys.argv[1]) as archive:
        equal, mean, variance = compare_features(archive)
        with archive.open(CLASSES) as raw:
            rows = list(csv.reader(io.TextIOWrapper(raw, encoding="utf-8")))[1:]
        names = {"1": "illicit", "2": "licit", "unknown": "unknown"}
        expected_labels = {int(tx_id): names[code] for tx_id, code in rows}
        actual_labels = dict(zip(nodes["tx_id"], nodes["label"], strict=True))
        with archive.open(EDGES) as raw:
            raw_edges = list(csv.reader(io.TextIOWrapper(raw, encoding="utf-8")))[1:]
    results.append(("features equal the raw CSV", equal, "every row and column"))
    results.append(("labels equal the raw CSV", actual_labels == expected_labels, "every row"))
    same_edges = np.array_equal(np.array(raw_edges, dtype=np.int64), edges.to_numpy())
    results.append(("edges equal the raw CSV", same_edges, "every row"))

    groups = {name: rows for name, rows in nodes.groupby("partition")}
    ranges = {p: (groups[p]["time_step"].min(), groups[p]["time_step"].max()) for p in groups}
    ordered = ranges["train"][1] < ranges["validation"][0] <= ranges["validation"][1]
    ordered = ordered and ranges["validation"][1] < ranges["test"][0]
    detail = ", ".join(f"{p.value} {ranges[p.value][0]}-{ranges[p.value][1]}" for p in Partition)
    results.append(("time ranges do not overlap", bool(ordered), detail))
    distinct = sum(rows["tx_id"].nunique() for rows in groups.values())
    results.append(("IDs are disjoint between partitions", distinct == len(nodes), f"{distinct:,}"))
    partition = nodes.set_index("tx_id")["partition"]
    crossing = (edges["source"].map(partition) != edges["target"].map(partition)).sum()
    results.append(("no edges cross partitions", crossing == 0, f"{crossing} crossing"))

    manifest = load_manifest(ROOT / "configs" / "elliptic_features.toml")
    expected_features = [f"f{i}" for i in manifest.allowed("primary")]
    for part in Partition:
        data = load_partition(PROCESSED, manifest, part, final_evaluation=part is Partition.TEST)
        labelled = (groups[part.value]["label"] != "unknown").sum()
        ok = len(data) == labelled and not (data["label"] == "unknown").any()
        ok = ok and data.columns[3:].tolist() == expected_features
        detail = f"{len(data):,} labelled rows, {len(expected_features)} features"
        results.append((f"loader: {part.value}", bool(ok), detail))

    components = component_count(nodes["tx_id"].to_numpy(), edges.to_numpy())
    results.append(("one connected component per time step", components == 49, f"{components}"))
    normalised = bool(np.all(abs(mean) < 1e-6) and np.all(abs(variance - 1) < 1e-3))
    detail = f"max |mean| {abs(mean).max():.1e}, variance {variance.min():.6f}-{variance.max():.6f}"
    results.append(("f2-f166 normalised over the whole dataset", normalised, detail))

    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return int(not all(ok for _, ok, _ in results))


if __name__ == "__main__":
    raise SystemExit(main())
