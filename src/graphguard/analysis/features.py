"""Feature statistics. Nothing here is fitted for later use by a model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, rankdata

NEAR_CONSTANT_SHARE = 0.99
STRONG_CORRELATION = 0.95


def summarise_feature(values: np.ndarray) -> dict:
    """Location, spread, shape, concentration and outliers for one feature."""
    quantiles = np.quantile(values, [0.01, 0.25, 0.5, 0.75, 0.99])
    p01, q25, median, q75, p99 = quantiles.tolist()
    mean, std = float(values.mean()), float(values.std())
    _, counts = np.unique(values, return_counts=True)
    iqr = q75 - q25
    outliers = (values < q25 - 1.5 * iqr) | (values > q75 + 1.5 * iqr)
    top_share = counts.max() / len(values)
    return {
        "mean": mean,
        "std": std,
        "min": float(values.min()),
        "p01": p01,
        "q25": q25,
        "median": median,
        "q75": q75,
        "p99": p99,
        "max": float(values.max()),
        "skewness": float(((values - mean) ** 3).mean() / std**3) if std else None,
        "distinct_values": len(counts),
        "most_common_value_share": float(top_share),
        "constant": len(counts) == 1,
        "near_constant": bool(top_share >= NEAR_CONSTANT_SHARE),
        # With an IQR of zero, every value that differs from the quartiles would be an "outlier".
        "iqr_outlier_share": float(outliers.mean()) if iqr else None,
    }


def separation_auc(values: np.ndarray, positive: np.ndarray) -> float | None:
    """Probability that a random positive has a higher value than a random negative.

    0.5 means no separation; values below 0.5 mean positives tend to be lower. Ties count half.
    """
    positives = int(positive.sum())
    negatives = len(positive) - positives
    if not positives or not negatives:
        return None
    rank_sum = rankdata(values)[positive].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def ks_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Largest gap between two cumulative distributions (0 = same, 1 = disjoint)."""
    return float(ks_2samp(first, second, method="asymp").statistic)


def strong_pairs(correlation: pd.DataFrame, threshold: float = STRONG_CORRELATION) -> list[dict]:
    """Feature pairs whose absolute correlation reaches the threshold, strongest first."""
    names = correlation.columns
    rows, columns = np.triu_indices(len(names), k=1)
    values = correlation.to_numpy()[rows, columns]
    pairs = [
        {"first": names[i], "second": names[j], "correlation": float(value)}
        for i, j, value in zip(rows, columns, values, strict=True)
        if abs(value) >= threshold
    ]
    return sorted(pairs, key=lambda pair: -abs(pair["correlation"]))


def variance_inflation(data: pd.DataFrame) -> dict[str, float]:
    """Variance inflation factor per feature. Infinity means an exact linear combination."""
    values = data.to_numpy(dtype=np.float64)
    std = values.std(axis=0)
    if (std == 0).any():
        raise ValueError("variance inflation is undefined for constant features")
    values = (values - values.mean(axis=0)) / std
    result = {}
    for i, name in enumerate(data.columns):
        others = np.delete(values, i, axis=1)
        coefficients = np.linalg.lstsq(others, values[:, i], rcond=None)[0]
        unexplained = float(((values[:, i] - others @ coefficients) ** 2).mean())
        result[name] = float("inf") if unexplained < 1e-10 else 1 / unexplained
    return result


def identical_rows(features: pd.DataFrame, positive: pd.Series) -> dict:
    """Count rows whose features equal another row's, and those whose labels then disagree."""
    groups = positive.groupby([features[name] for name in features.columns], sort=False)
    size = groups.transform("size")
    share = groups.transform("mean")
    return {
        "rows": len(features),
        "distinct_rows": int(groups.ngroups),
        "rows_with_a_twin": int((size > 1).sum()),
        "rows_with_conflicting_labels": int(((share > 0) & (share < 1)).sum()),
    }
