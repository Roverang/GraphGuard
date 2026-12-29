"""Ingestion tests on small synthetic zips. These never read the real dataset."""

import zipfile

import pandas as pd
import pytest

from graphguard.features.manifest import load_manifest
from graphguard.preprocessing import ingest as module
from graphguard.preprocessing.ingest import (
    CLASSES,
    EDGES,
    FEATURES,
    OUTPUTS,
    DataValidationError,
    ingest,
    sha256_of,
)
from graphguard.preprocessing.load import load_edges, load_partition
from graphguard.preprocessing.split import Partition

from .test_feature_manifest import MANIFEST

# (tx_id, time step, class code)
ROWS = [
    (10, 1, "1"),
    (11, 1, "2"),
    (12, 29, "unknown"),
    (13, 29, "2"),
    (20, 30, "1"),
    (21, 34, "2"),
    (30, 35, "2"),
    (31, 49, "unknown"),
    (32, 49, "1"),
]
EDGE_ROWS = [(10, 11), (12, 13), (31, 32)]


def value(tx_id, feature):
    return tx_id + feature / 1000


def feature_line(tx_id, step, override=None):
    cells = [str(value(tx_id, i)) for i in range(2, 167)]
    for feature, text in (override or {}).items():
        cells[feature - 2] = text
    return ",".join([str(tx_id), str(step), *cells])


def make_zip(path, rows=ROWS, edges=EDGE_ROWS, class_rows=None, overrides=None, extra=()):
    overrides = overrides or {}
    class_rows = class_rows or [(tx_id, code) for tx_id, _, code in rows]
    lines = [feature_line(tx_id, step, overrides.get(tx_id)) for tx_id, step, _ in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(FEATURES, "\n".join([*lines, *extra]) + "\n")
        archive.writestr(CLASSES, "txId,class\n" + "".join(f"{i},{c}\n" for i, c in class_rows))
        archive.writestr(EDGES, "txId1,txId2\n" + "".join(f"{a},{b}\n" for a, b in edges))
    return path


def test_values_ids_labels_and_partitions_are_preserved(tmp_path):
    summary = ingest(make_zip(tmp_path / "a.zip"), tmp_path / "out")
    nodes = pd.read_parquet(tmp_path / "out" / "nodes.parquet")
    features = pd.read_parquet(tmp_path / "out" / "features.parquet")
    edges = pd.read_parquet(tmp_path / "out" / "edges.parquet")

    assert nodes["tx_id"].tolist() == features["tx_id"].tolist() == [row[0] for row in ROWS]
    names = {"1": "illicit", "2": "licit", "unknown": "unknown"}
    assert nodes["label"].tolist() == [names[row[2]] for row in ROWS]
    assert nodes["partition"].tolist() == ["train"] * 4 + ["validation"] * 2 + ["test"] * 3
    assert features.columns.tolist() == ["tx_id", "time_step", *(f"f{i}" for i in range(2, 167))]
    assert features["f166"].tolist() == [value(row[0], 166) for row in ROWS]
    assert list(edges.itertuples(index=False, name=None)) == EDGE_ROWS
    assert summary["labels"] == {"illicit": 3, "licit": 4, "unknown": 2}
    assert "illicit" not in summary["partitions"]["test"]


def test_ingestion_is_reproducible_and_batch_size_does_not_matter(tmp_path, monkeypatch):
    archive = make_zip(tmp_path / "a.zip")
    ingest(archive, tmp_path / "one")
    ingest(archive, tmp_path / "two")
    for name in OUTPUTS:
        assert sha256_of(tmp_path / "one" / name) == sha256_of(tmp_path / "two" / name)

    monkeypatch.setattr(module, "ROWS_PER_GROUP", 2)
    monkeypatch.setattr(module, "BLOCK_BYTES", 4096)
    ingest(archive, tmp_path / "small")
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "one" / "features.parquet"),
        pd.read_parquet(tmp_path / "small" / "features.parquet"),
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rows": [*ROWS, ROWS[0]]}, "duplicate transaction IDs in features"),
        (
            {"class_rows": [*((i, c) for i, _, c in ROWS), (10, "2")]},
            "duplicate transaction IDs in classes",
        ),
        ({"class_rows": [(i, c) for i, _, c in ROWS[1:]]}, "only one of features and classes"),
        ({"class_rows": [(i, "3") for i, _, _ in ROWS]}, "unexpected class code"),
        ({"rows": [*ROWS, (40, 50, "1")]}, "outside 1-49"),
        ({"edges": [(10, 999)]}, "not known transactions"),
        ({"edges": [(10, 20)]}, "different time steps"),
        ({"edges": [(10, 10)]}, "to itself"),
        ({"edges": [(10, 11), (10, 11)]}, "duplicate edges"),
        ({"overrides": {11: {7: ""}}}, "missing feature values"),
        ({"overrides": {11: {7: "nan"}}}, "missing|infinite or NaN"),
        ({"overrides": {11: {7: "inf"}}}, "infinite or NaN"),
        ({"overrides": {11: {7: "abc"}}}, "conversion error"),
        ({"extra": ["99,1,0.5"]}, "167 columns"),
    ],
)
def test_bad_data_is_rejected_and_leaves_no_output(tmp_path, changes, message):
    archive = make_zip(tmp_path / "bad.zip", **changes)
    with pytest.raises(ValueError, match=message):
        ingest(archive, tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []


def test_missing_file_is_rejected(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as archive:
        archive.writestr(CLASSES, "txId,class\n")
    with pytest.raises(DataValidationError, match="missing"):
        ingest(tmp_path / "a.zip", tmp_path / "out")


def test_loader_uses_allowed_features_and_drops_unknown_labels(tmp_path):
    ingest(make_zip(tmp_path / "a.zip"), tmp_path)
    manifest = load_manifest(MANIFEST)
    train = load_partition(tmp_path, manifest, Partition.TRAIN)
    assert train["tx_id"].tolist() == [10, 11, 13]
    expected = [f"f{i}" for i in manifest.allowed("primary")]
    assert train.columns.tolist() == ["tx_id", "time_step", "label", *expected]
    assert train["f22"].tolist() == [value(i, 22) for i in (10, 11, 13)]
    assert len(load_partition(tmp_path, manifest, Partition.TRAIN, labelled_only=False)) == 4


def test_loader_guards_test_data_and_excluded_features(tmp_path):
    ingest(make_zip(tmp_path / "a.zip"), tmp_path)
    manifest = load_manifest(MANIFEST)
    with pytest.raises(PermissionError, match="reserved"):
        load_partition(tmp_path, manifest, Partition.TEST)
    with pytest.raises(ValueError, match="not model inputs"):
        load_partition(tmp_path, manifest, Partition.TRAIN, use="excluded")
    assert len(load_partition(tmp_path, manifest, Partition.TEST, final_evaluation=True)) == 2


def test_edges_are_loaded_for_one_partition_only(tmp_path):
    ingest(make_zip(tmp_path / "a.zip"), tmp_path)
    assert load_edges(tmp_path, Partition.TRAIN).to_numpy().tolist() == [[10, 11], [12, 13]]
    assert load_edges(tmp_path, Partition.VALIDATION).empty
    with pytest.raises(PermissionError, match="reserved"):
        load_edges(tmp_path, Partition.TEST)


def test_later_data_does_not_change_training_data(tmp_path):
    """Nothing is fitted across partitions, so changing test rows must not affect training rows."""
    ingest(make_zip(tmp_path / "a.zip"), tmp_path / "a")
    ingest(make_zip(tmp_path / "b.zip", overrides={30: {2: "1e9"}}), tmp_path / "b")
    manifest = load_manifest(MANIFEST)
    pd.testing.assert_frame_equal(
        load_partition(tmp_path / "a", manifest, Partition.TRAIN),
        load_partition(tmp_path / "b", manifest, Partition.TRAIN),
    )
