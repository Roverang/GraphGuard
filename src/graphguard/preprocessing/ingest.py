"""Convert the official Elliptic zip to validated Parquet files.

The CSV files are streamed from the zip in batches, so the full feature table is never in memory.
Values are copied unchanged: nothing is scaled, filled in or dropped. Any inconsistency raises
DataValidationError and no output is left behind.

Outputs:
    nodes.parquet     tx_id, time_step, label, partition
    features.parquet  tx_id, time_step, f2 ... f166 (f1 is the time step)
    edges.parquet     source, target (money flows from source to target)
"""

from __future__ import annotations

import hashlib
import shutil
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from graphguard.preprocessing.labels import Label, is_supervised, parse_label
from graphguard.preprocessing.split import Partition, partition_of

FOLDER = "elliptic_bitcoin_dataset"
CLASSES = f"{FOLDER}/elliptic_txs_classes.csv"
EDGES = f"{FOLDER}/elliptic_txs_edgelist.csv"
FEATURES = f"{FOLDER}/elliptic_txs_features.csv"

FEATURE_NAMES = tuple(f"f{i}" for i in range(2, 167))
FEATURE_SCHEMA = pa.schema(
    [("tx_id", pa.int64()), ("time_step", pa.int16())]
    + [(name, pa.float64()) for name in FEATURE_NAMES]
)
OUTPUTS = ("nodes.parquet", "features.parquet", "edges.parquet")

BLOCK_BYTES = 8 * 1024 * 1024
ROWS_PER_GROUP = 20_000


class DataValidationError(ValueError):
    """The raw data breaks an assumption. Investigate it; do not repair it silently."""


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _require(count: int, problem: str) -> None:
    if count:
        raise DataValidationError(f"{count} {problem}")


def _read_small_csv(archive: zipfile.ZipFile, member: str, types: dict[str, pa.DataType]):
    with archive.open(member) as file:
        table = pacsv.read_csv(
            file, convert_options=pacsv.ConvertOptions(column_types=types, null_values=[""])
        )
    if table.column_names != list(types):
        raise DataValidationError(f"{member}: expected columns {list(types)}")
    _require(sum(column.null_count for column in table.columns), f"missing values in {member}")
    return table.to_pandas()


def _feature_batches(archive: zipfile.ZipFile) -> Iterator[pa.Table]:
    """Yield validated feature rows in fixed-size groups, in file order."""
    with archive.open(FEATURES) as file:
        reader = pacsv.open_csv(
            file,
            read_options=pacsv.ReadOptions(
                block_size=BLOCK_BYTES, column_names=FEATURE_SCHEMA.names
            ),
            convert_options=pacsv.ConvertOptions(column_types=FEATURE_SCHEMA),
        )
        pending: list[pa.RecordBatch] = []
        for batch in reader:
            _require(sum(column.null_count for column in batch.columns), "missing feature values")
            for name in FEATURE_NAMES:
                if not pc.all(pc.is_finite(batch.column(name)), min_count=0).as_py():
                    raise DataValidationError(f"feature {name} has infinite or NaN values")
            pending.append(batch)
            table = pa.Table.from_batches(pending)
            while table.num_rows >= ROWS_PER_GROUP:
                yield table.slice(0, ROWS_PER_GROUP)
                table = table.slice(ROWS_PER_GROUP)
            pending = table.to_batches()
        if pending:
            yield pa.Table.from_batches(pending)


def _write_features(archive: zipfile.ZipFile, path: Path) -> pd.DataFrame:
    """Stream features to Parquet and return only the IDs and time steps."""
    keys = []
    with pq.ParquetWriter(path, FEATURE_SCHEMA, compression="zstd", use_dictionary=False) as writer:
        for table in _feature_batches(archive):
            writer.write_table(table, row_group_size=ROWS_PER_GROUP)
            keys.append(table.select(["tx_id", "time_step"]).to_pandas())
    if not keys:
        raise DataValidationError("the feature file has no rows")
    return pd.concat(keys, ignore_index=True)


def _build_nodes(keys: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    _require(int(keys["tx_id"].duplicated().sum()), "duplicate transaction IDs in features")
    _require(int(classes["txId"].duplicated().sum()), "duplicate transaction IDs in classes")
    _require(
        len(np.setxor1d(keys["tx_id"], classes["txId"])),
        "transaction IDs found in only one of features and classes",
    )
    try:
        labels = {code: parse_label(code).value for code in classes["class"].unique()}
        partitions = {step: partition_of(step).value for step in keys["time_step"].unique()}
    except ValueError as error:
        raise DataValidationError(str(error)) from error

    codes = classes.set_index("txId")["class"]
    return keys.assign(
        label=keys["tx_id"].map(codes).map(labels),
        partition=keys["time_step"].map(partitions),
    )


def _validate_edges(edges: pd.DataFrame, nodes: pd.DataFrame) -> None:
    steps = nodes.set_index("tx_id")["time_step"]
    known = edges.isin(steps.index)
    _require(int((~known).to_numpy().sum()), "edge endpoints that are not known transactions")
    _require(int((edges["source"] == edges["target"]).sum()), "edges from a transaction to itself")
    _require(int(edges.duplicated().sum()), "duplicate edges")
    source_step = edges["source"].map(steps)
    target_step = edges["target"].map(steps)
    _require(int((source_step != target_step).sum()), "edges between different time steps")


def _summarise(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict:
    """Counts for the quality report. Test-period classes are deliberately not broken down."""
    supervised = nodes["label"].isin([label.value for label in Label if is_supervised(label)])
    partitions = {}
    for partition in Partition:
        rows = nodes[nodes["partition"] == partition.value]
        summary = {
            "transactions": len(rows),
            "labelled": int(supervised[rows.index].sum()),
            "first_time_step": int(rows["time_step"].min()) if len(rows) else None,
            "last_time_step": int(rows["time_step"].max()) if len(rows) else None,
        }
        if partition is not Partition.TEST:
            summary["illicit"] = int((rows["label"] == Label.ILLICIT.value).sum())
        partitions[partition.value] = summary
    return {
        "transactions": len(nodes),
        "edges": len(edges),
        "time_steps": int(nodes["time_step"].nunique()),
        "feature_columns_including_time_step": len(FEATURE_NAMES) + 1,
        "labels": {label.value: int((nodes["label"] == label.value).sum()) for label in Label},
        "partitions": partitions,
    }


def ingest(archive_path: Path, output_dir: Path) -> dict:
    """Validate the zip, write the Parquet files and return summary counts."""
    staging = output_dir / ".partial"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            missing = {CLASSES, EDGES, FEATURES} - set(archive.namelist())
            if missing:
                raise DataValidationError(f"the zip is missing {sorted(missing)}")
            classes = _read_small_csv(archive, CLASSES, {"txId": pa.int64(), "class": pa.string()})
            edges = _read_small_csv(
                archive, EDGES, {"txId1": pa.int64(), "txId2": pa.int64()}
            ).set_axis(["source", "target"], axis=1)
            keys = _write_features(archive, staging / "features.parquet")

        nodes = _build_nodes(keys, classes)
        _validate_edges(edges, nodes)
        nodes.to_parquet(staging / "nodes.parquet", index=False, compression="zstd")
        edges.to_parquet(staging / "edges.parquet", index=False, compression="zstd")
        for name in OUTPUTS:
            (staging / name).replace(output_dir / name)
        return _summarise(nodes, edges)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
