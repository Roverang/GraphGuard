"""Metrics, threshold choice and paired bootstrap intervals."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def best_f1_threshold(positive: np.ndarray, scores: np.ndarray) -> float:
    """Threshold with the highest F1 (predict positive at or above it). Ties take the highest."""
    precision, recall, thresholds = precision_recall_curve(positive, scores)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0
    )
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate(positive: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """All protocol metrics for the illicit class at a fixed threshold."""
    predicted = scores >= threshold
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "average_precision": float(average_precision_score(positive, scores)),
        "roc_auc": float(roc_auc_score(positive, scores)),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if tp else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": int(len(positive) - tp - fp - fn),
    }


def bootstrap_weights(strata: np.ndarray, samples: int, seed: int) -> np.ndarray:
    """How often each row is drawn in each sample, resampling within every stratum."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((samples, len(strata)), dtype=np.int16)
    for value in np.unique(strata):
        rows = np.flatnonzero(strata == value)
        weights[:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), samples)
    return weights


def weighted_average_precision(
    positive: np.ndarray, scores: np.ndarray, weights: np.ndarray, chunk: int = 16
) -> np.ndarray:
    """Average precision for every row of bootstrap weights. Tied scores count as one step."""
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    hit_rows = np.flatnonzero(positive[order])
    # Position of the last row sharing each positive's score, and the positives up to there.
    ends = np.searchsorted(-ordered, -ordered[hit_rows], side="right") - 1
    hits_until = np.searchsorted(hit_rows, ends, side="right") - 1
    result = np.empty(len(weights))
    for start in range(0, len(weights), chunk):  # Small blocks stay in the processor cache.
        drawn = weights[start : start + chunk].take(order, axis=1)
        flagged = np.cumsum(drawn, axis=1, dtype=np.int32)[:, ends]
        gained = drawn[:, hit_rows]
        hits = np.cumsum(gained, axis=1, dtype=np.int32)
        precision = hits[:, hits_until] / np.maximum(flagged, 1)
        result[start : start + chunk] = (gained * precision).sum(axis=1) / hits[:, -1]
    return result


def interval(values: np.ndarray, level: float = 0.95) -> list[float]:
    tail = (1 - level) / 2
    return np.quantile(values, [tail, 1 - tail]).tolist()
