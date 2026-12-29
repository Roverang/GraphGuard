"""Load ingested data one partition at a time, using only features the manifest allows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from graphguard.features.manifest import FeatureManifest
from graphguard.preprocessing.labels import Label, is_supervised
from graphguard.preprocessing.split import TIME_STEPS, Partition

# All released features, including those that use the future. Only for measuring how much they
# inflate results, never for a headline comparison.
LEAKY_REFERENCE = "leaky_reference"


def _partition_filter(partition: Partition, final_evaluation: bool) -> list[tuple]:
    if partition is Partition.TEST and not final_evaluation:
        raise PermissionError("test data is reserved: pass final_evaluation=True")
    steps = TIME_STEPS[partition]
    return [("time_step", ">=", steps.start), ("time_step", "<", steps.stop)]


def load_edges(
    processed_dir: Path, partition: Partition, *, final_evaluation: bool = False
) -> pd.DataFrame:
    """Return the directed edges inside one partition. No edge crosses time steps."""
    nodes = pd.read_parquet(
        processed_dir / "nodes.parquet",
        columns=["tx_id"],
        filters=_partition_filter(partition, final_evaluation),
    )
    edges = pd.read_parquet(processed_dir / "edges.parquet")
    return edges[edges["source"].isin(nodes["tx_id"])].reset_index(drop=True)


def load_partition(
    processed_dir: Path,
    manifest: FeatureManifest,
    partition: Partition,
    *,
    use: str = "primary",
    labelled_only: bool = True,
    final_evaluation: bool = False,
) -> pd.DataFrame:
    """Return tx_id, time_step, label and the features allowed for one use.

    Test data needs final_evaluation=True, so it cannot be loaded by accident.
    """
    if use == LEAKY_REFERENCE:
        numbers = range(2, manifest.feature_count + 1)
    elif use in {"primary", "separate"}:
        numbers = manifest.allowed(use)
    else:
        raise ValueError(f"features marked {use!r} are not model inputs")
    in_partition = _partition_filter(partition, final_evaluation)
    columns = [f"f{i}" for i in numbers]
    nodes = pd.read_parquet(
        processed_dir / "nodes.parquet",
        columns=["tx_id", "time_step", "label"],
        filters=in_partition,
    )
    features = pd.read_parquet(
        processed_dir / "features.parquet", columns=["tx_id", *columns], filters=in_partition
    )
    data = nodes.merge(features, on="tx_id", how="inner", validate="one_to_one")
    if not len(data) == len(nodes) == len(features):
        raise ValueError("nodes and features do not match; run ingestion again")
    if labelled_only:
        supervised = [label.value for label in Label if is_supervised(label)]
        data = data[data["label"].isin(supervised)].reset_index(drop=True)
    return data
