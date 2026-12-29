"""Statistical and graph functions checked against small cases worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from graphguard.analysis.features import (
    identical_rows,
    ks_distance,
    separation_auc,
    strong_pairs,
    summarise_feature,
    variance_inflation,
)
from graphguard.analysis.graph import (
    component_sizes,
    degrees,
    density,
    edge_positions,
    expected_homophily_within_groups,
    induced_edges,
    label_mixing,
    synthetic_graph,
)

# 0 -> 1 -> 2, 0 -> 2, 3 -> 4, and node 5 alone
SOURCE = np.array([0, 1, 0, 3])
TARGET = np.array([1, 2, 2, 4])


def test_summary_statistics():
    summary = summarise_feature(np.array([1.0, 2.0, 3.0, 4.0, 100.0]))
    assert (summary["mean"], summary["median"], summary["max"]) == (22.0, 3.0, 100.0)
    assert summary["iqr_outlier_share"] == 0.2
    assert summary["skewness"] > 0
    assert not summary["constant"] and not summary["near_constant"]


def test_constant_and_near_constant_features():
    constant = summarise_feature(np.zeros(10))
    assert constant["constant"] and constant["near_constant"]
    assert constant["skewness"] is None and constant["iqr_outlier_share"] is None
    nearly = summarise_feature(np.array([0.0] * 99 + [1.0]))
    assert nearly["near_constant"] and not nearly["constant"]


@pytest.mark.parametrize(
    ("values", "expected"),
    [([1, 2, 3, 4], 1.0), ([4, 3, 2, 1], 0.0), ([5, 5, 5, 5], 0.5), ([1, 3, 2, 4], 0.75)],
)
def test_separation_auc(values, expected):
    positive = np.array([False, False, True, True])
    assert separation_auc(np.array(values), positive) == expected


def test_separation_auc_needs_both_classes():
    assert separation_auc(np.array([1, 2]), np.array([True, True])) is None


def test_ks_distance():
    assert ks_distance(np.arange(10), np.arange(10)) == 0
    assert ks_distance(np.arange(10), np.arange(10) + 100) == 1


def test_collinearity_checks():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=500), rng.normal(size=500)
    data = pd.DataFrame({"a": a, "b": b, "sum": a + b, "free": rng.normal(size=500)})
    inflation = variance_inflation(data)
    assert inflation["a"] == inflation["b"] == inflation["sum"] == float("inf")
    assert inflation["free"] == pytest.approx(1, abs=0.05)
    pairs = strong_pairs(pd.DataFrame({"a": a, "minus_a": -a, "b": b}).corr())
    assert [(p["first"], p["second"]) for p in pairs] == [("a", "minus_a")]
    with pytest.raises(ValueError, match="constant"):
        variance_inflation(pd.DataFrame({"a": a, "zero": 0.0}))


def test_identical_rows_and_conflicting_labels():
    features = pd.DataFrame({"x": [1, 1, 2, 2, 3], "y": [0, 0, 0, 0, 0]})
    result = identical_rows(features, pd.Series([True, False, True, True, False]))
    assert result == {
        "rows": 5,
        "distinct_rows": 3,
        "rows_with_a_twin": 4,
        "rows_with_conflicting_labels": 2,
    }


def test_edge_positions_reject_unknown_ids():
    ids = pd.Series([30, 10, 20])
    source, target = edge_positions(ids, pd.DataFrame({"source": [10], "target": [30]}))
    assert (source.tolist(), target.tolist()) == ([1], [0])
    with pytest.raises(ValueError, match="outside this graph"):
        edge_positions(ids, pd.DataFrame({"source": [10], "target": [99]}))


def test_degrees_keep_direction():
    incoming, outgoing = degrees(6, SOURCE, TARGET)
    assert incoming.tolist() == [0, 1, 2, 0, 1, 0]
    assert outgoing.tolist() == [2, 1, 0, 1, 0, 0]


def test_density_and_components():
    assert density(3, 3) == 0.5
    assert density(1, 0) == 0
    assert component_sizes(6, SOURCE, TARGET).tolist() == [3, 2, 1]


def test_induced_edges_are_renumbered():
    keep = np.array([True, False, True, True, True, False])
    source, target = induced_edges(keep, SOURCE, TARGET)
    assert list(zip(source.tolist(), target.tolist(), strict=True)) == [(0, 1), (2, 3)]


def test_label_mixing():
    source = np.array([True, True, False, False])
    target = np.array([True, False, False, False])
    result = label_mixing(source, target)
    assert result["illicit_to_licit"] == 1 and result["licit_to_illicit"] == 0
    assert result["observed_homophily"] == 0.75
    assert result["expected_homophily"] == 0.5
    assert result["assortativity"] == 0.5
    assert result["illicit_child_share_given_illicit_parent"] == 0.5
    with pytest.raises(ValueError, match="no edges"):
        label_mixing(np.array([], dtype=bool), np.array([], dtype=bool))


def test_within_group_expectation_removes_differences_between_groups():
    """Group 0 is all licit and group 1 all illicit, so agreement carries no information."""
    labels = np.array([False, False, True, True])
    assert label_mixing(labels, labels)["expected_homophily"] == 0.5
    assert expected_homophily_within_groups(labels, labels, np.array([0, 0, 1, 1])) == 1


def test_synthetic_graph_is_repeatable_and_links_run_forward():
    labels, source, target = synthetic_graph(size=30, seed=1)
    again = synthetic_graph(size=30, seed=1)
    assert labels == again[0] and np.array_equal(source, again[1])
    assert len(labels) == 30 and (source < target).all()
    assert set(target.tolist()) == set(range(1, 30))  # Every later node has a parent.
