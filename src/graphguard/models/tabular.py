"""Traditional models and their search spaces."""

from __future__ import annotations

import numpy as np
from scipy.stats import loguniform
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

JOBS = 4
WEIGHTS = [None, "balanced", {0: 1, 1: 3}]
SEARCH_SPACES = {
    "logistic_regression": {"alpha": loguniform(0.1, 1e4), "class_weight": WEIGHTS},
    "random_forest": {
        "max_depth": [5, 10, 20, None],
        "min_samples_leaf": [1, 5, 20, 50],
        "max_features": ["sqrt", 0.3, 0.6],
        "class_weight": WEIGHTS,
    },
    "gradient_boosting": {
        "learning_rate": loguniform(0.02, 0.3),
        "max_iter": [100, 200, 400],
        "max_leaf_nodes": [7, 15, 31],
        "min_samples_leaf": [20, 50, 100],
        "l2_regularization": loguniform(1e-3, 10),
        "max_features": [0.3, 0.6, 1.0],
        "class_weight": WEIGHTS,
    },
}


def sample_settings(family: str, trials: int, seed: int) -> list[dict]:
    return list(ParameterSampler(SEARCH_SPACES[family], trials, random_state=seed))


def score(model, features) -> np.ndarray:
    """Full-precision illicit scores."""
    if isinstance(model, RandomForestClassifier):
        model.n_jobs = 1  # With several threads, trees are summed in a varying order.
    return model.predict_proba(features)[:, 1]


def build(family: str, settings: dict, seed: int):
    """Create an unfitted model. Every step is fitted later, on training data only."""
    if family == "logistic_regression":
        return make_pipeline(
            QuantileTransformer(output_distribution="normal", random_state=seed),
            LogisticRegression(max_iter=2000, **settings),
        )
    if family == "random_forest":
        return RandomForestClassifier(200, n_jobs=JOBS, random_state=seed, **settings)
    if family == "gradient_boosting":
        # Built-in early stopping would use a random split of training rows, so it stays off.
        return HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **settings)
    raise ValueError(f"unknown model family {family!r}")
