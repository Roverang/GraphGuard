"""Model, metric and graph-feature checks on small synthetic data."""

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import average_precision_score

from graphguard.analysis.graph import induced_edges
from graphguard.evaluation.metrics import (
    best_f1_threshold,
    bootstrap_weights,
    evaluate,
    weighted_average_precision,
)
from graphguard.features.ancestry import ancestry_features
from graphguard.models import gnn, tabular

# 0 -> 2, 1 -> 2, 2 -> 3, and node 4 alone
SOURCE, TARGET = np.array([0, 1, 2]), np.array([2, 2, 3])
VALUES = pd.DataFrame({"x": [1.0, 3.0, 10.0, 20.0, 5.0]})


def test_ancestry_features_by_hand():
    result = ancestry_features(VALUES, SOURCE, TARGET)
    assert result["parent_mean_x"].tolist() == [0, 0, 2, 10, 0]
    assert result["parent_max_x"].tolist() == [0, 0, 3, 10, 0]
    assert result["grandparent_mean_x"].tolist() == [0, 0, 0, 2, 0]
    assert result["ancestor_depth"].tolist() == [0, 0, 1, 2, 0]
    assert result["has_parent"].tolist() == [0, 0, 1, 1, 0]
    assert np.expm1(result["parents"]).round(9).tolist() == [0, 0, 2, 1, 0]


def test_ancestry_features_never_see_children():
    """Changing a child, or adding one, must not change any earlier transaction."""
    before = ancestry_features(VALUES, SOURCE, TARGET)
    changed = VALUES.copy()
    changed.loc[3, "x"] = -999
    after = ancestry_features(changed, np.append(SOURCE, 4), np.append(TARGET, 3))
    pd.testing.assert_frame_equal(before.loc[[0, 1, 2, 4]], after.loc[[0, 1, 2, 4]])


def graph_of(values):
    labelled = np.array([True, True, True, True, False])
    positive = np.array([True, False, True, False, False])
    return gnn.make_graph(values, SOURCE, TARGET, labelled, positive)


@pytest.mark.parametrize("use_edges", [True, False])
def test_gnn_uses_ancestors_only(use_edges):
    torch.manual_seed(0)
    settings = {"hidden": 8, "layers": 2, "dropout": 0.0}
    model = gnn.build(1, settings, use_edges)
    base = model(graph_of(VALUES))
    child_changed = VALUES.copy()
    child_changed.loc[3, "x"] = 50
    parent_changed = VALUES.copy()
    parent_changed.loc[0, "x"] = 50
    assert torch.equal(base[:3], model(graph_of(child_changed))[:3])
    moved = model(graph_of(parent_changed)) != base
    assert moved.tolist() == [True, False, use_edges, use_edges, False]


def test_dropping_irrelevant_nodes_keeps_scores_identical():
    """Only node 2 is labelled, so node 3 (its child) and node 4 (unlinked) can be dropped."""
    labelled = np.array([False, False, True, False, False])
    keep = gnn.relevant_nodes(labelled, SOURCE, TARGET, hops=2)
    assert keep.tolist() == [True, True, True, False, False]
    full = gnn.make_graph(VALUES, SOURCE, TARGET, labelled, labelled)
    source, target = induced_edges(keep, SOURCE, TARGET)
    small = gnn.make_graph(VALUES[keep], source, target, labelled[keep], labelled[keep])
    model = gnn.build(1, {"hidden": 8, "layers": 2, "dropout": 0.0}, use_edges=True)
    assert np.allclose(gnn.predict(model, full), gnn.predict(model, small))


def test_gnn_training_is_reproducible():
    settings = {
        "hidden": 8,
        "layers": 1,
        "dropout": 0.2,
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "positive_weight": 1.0,
    }
    graph = graph_of(VALUES / 10)
    first, second = (
        gnn.predict(gnn.train(settings, graph, graph, True, seed=3)[0], graph) for _ in range(2)
    )
    assert np.array_equal(first, second) and len(first) == 4


@pytest.mark.parametrize("family", tabular.SEARCH_SPACES)
def test_tabular_models_fit_and_repeat(family):
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    positive = features["a"].to_numpy() > 0.8
    settings = tabular.sample_settings(family, 2, seed=0)
    assert settings == tabular.sample_settings(family, 2, seed=0)
    scores = [
        tabular.score(tabular.build(family, settings[0], 1).fit(features, positive), features)
        for _ in range(2)
    ]
    assert np.array_equal(*scores)


def test_threshold_and_metrics():
    positive = np.array([True, True, False, False])
    scores = np.array([0.9, 0.6, 0.7, 0.1])
    assert best_f1_threshold(positive, scores) == 0.6
    result = evaluate(positive, scores, 0.6)
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (2, 1, 0, 1)
    assert result["f1"] == pytest.approx(0.8)
    # F1 is equal at 0.9 and 0.5 here; the protocol takes the higher threshold.
    tied = best_f1_threshold(np.array([True, False, False, True]), np.array([0.9, 0.7, 0.6, 0.5]))
    assert tied == 0.9


def test_bootstrap_matches_scikit_learn_and_keeps_strata():
    rng = np.random.default_rng(0)
    positive = rng.random(200) < 0.2
    scores = rng.random(200).round(1)  # Rounding creates ties.
    strata = np.repeat([1, 2], 100)
    weights = bootstrap_weights(strata, 7, seed=0)
    assert (weights[:, :100].sum(axis=1) == 100).all()
    expected = [average_precision_score(positive, scores, sample_weight=row) for row in weights]
    assert weighted_average_precision(positive, scores, weights, chunk=3) == pytest.approx(expected)
