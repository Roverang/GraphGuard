"""Graph features for each transaction, using only the transactions that funded it.

Parents always come before their children, so everything here is known when a transaction occurs.
Children, and therefore out-degree, are never used, and neither are labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_array

MAX_DEPTH = 10


def parent_matrix(node_count: int, source: np.ndarray, target: np.ndarray) -> csr_array:
    """Matrix whose product with node values averages them over each node's parents."""
    in_degree = np.bincount(target, minlength=node_count)
    return csr_array((1 / in_degree[target], (target, source)), shape=(node_count, node_count))


def ancestry_features(features: pd.DataFrame, source: np.ndarray, target: np.ndarray):
    """Structure of the funding history, plus parent and grandparent averages of each feature.

    Transactions without parents get 0, which is the average of the released features.
    """
    count = len(features)
    in_degree = np.bincount(target, minlength=count)
    values = features.to_numpy()
    average = parent_matrix(count, source, target)
    parent_mean = average @ values
    parent_max = np.full(values.shape, -np.inf)
    np.maximum.at(parent_max, target, values[source])
    parent_max[in_degree == 0] = 0

    # Longest chain of ancestors, capped at MAX_DEPTH.
    depth = np.zeros(count)
    has_ancestor = np.ones(count, dtype=bool)
    for _ in range(MAX_DEPTH):
        reached = np.zeros(count, dtype=bool)
        reached[target[has_ancestor[source]]] = True
        depth += reached
        has_ancestor = reached

    grandparent_links = np.bincount(target, weights=in_degree[source], minlength=count)
    columns = {
        "parents": np.log1p(in_degree),
        "grandparent_links": np.log1p(grandparent_links),
        "ancestor_depth": depth,
        "has_parent": (in_degree > 0).astype(float),
    }
    for prefix, block in (
        ("parent_mean", parent_mean),
        ("parent_max", parent_max),
        ("grandparent_mean", average @ parent_mean),
    ):
        columns |= {f"{prefix}_{name}": block[:, i] for i, name in enumerate(features.columns)}
    return pd.DataFrame(columns, index=features.index)
