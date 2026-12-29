"""Descriptive statistics for directed transaction graphs.

Edges run from a transaction (parent) to a later one that spends its outputs (child).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components


def edge_positions(tx_ids: pd.Series, edges: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Translate edge IDs to row positions. Unknown IDs raise ValueError."""
    index = pd.Index(tx_ids)
    source = index.get_indexer(edges["source"])
    target = index.get_indexer(edges["target"])
    if (source < 0).any() or (target < 0).any():
        raise ValueError("an edge refers to a transaction outside this graph")
    return source, target


def degrees(node_count: int, source: np.ndarray, target: np.ndarray) -> tuple:
    """Return (in-degree, out-degree) for every node."""
    return np.bincount(target, minlength=node_count), np.bincount(source, minlength=node_count)


def density(node_count: int, edge_count: int) -> float:
    """Share of possible directed edges, without self-links, that exist."""
    return edge_count / (node_count * (node_count - 1)) if node_count > 1 else 0.0


def component_sizes(node_count: int, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Sizes of weakly connected components, largest first."""
    graph = coo_array((np.ones(len(source), dtype=np.int8), (source, target)), (node_count,) * 2)
    _, membership = connected_components(graph, directed=True, connection="weak")
    return np.sort(np.bincount(membership))[::-1]


def induced_edges(keep: np.ndarray, source: np.ndarray, target: np.ndarray) -> tuple:
    """Edges with both ends in `keep`, renumbered to positions within the kept nodes."""
    position = np.cumsum(keep) - 1
    inside = keep[source] & keep[target]
    return position[source[inside]], position[target[inside]]


def label_mixing(positive_source: np.ndarray, positive_target: np.ndarray) -> dict:
    """Compare labels at both ends of directed edges whose two ends are labelled.

    `expected_homophily` is the agreement expected if source and target labels were independent.
    `assortativity` rescales agreement: 0 matches that expectation and 1 is perfect agreement.
    """
    total = len(positive_source)
    if not total:
        raise ValueError("no edges with two labelled ends")
    counts = {
        "illicit_to_illicit": int((positive_source & positive_target).sum()),
        "illicit_to_licit": int((positive_source & ~positive_target).sum()),
        "licit_to_illicit": int((~positive_source & positive_target).sum()),
        "licit_to_licit": int((~positive_source & ~positive_target).sum()),
    }
    observed = (counts["illicit_to_illicit"] + counts["licit_to_licit"]) / total
    p, q = float(positive_source.mean()), float(positive_target.mean())
    expected = p * q + (1 - p) * (1 - q)

    def share(part: int, whole: int) -> float | None:
        return part / whole if whole else None

    from_illicit = counts["illicit_to_illicit"] + counts["illicit_to_licit"]
    from_licit = counts["licit_to_illicit"] + counts["licit_to_licit"]
    return {
        "edges": total,
        **counts,
        "observed_homophily": observed,
        "expected_homophily": expected,
        "assortativity": (observed - expected) / (1 - expected) if expected < 1 else None,
        "illicit_child_share_given_illicit_parent": share(
            counts["illicit_to_illicit"], from_illicit
        ),
        "illicit_child_share_given_licit_parent": share(counts["licit_to_illicit"], from_licit),
    }


def expected_homophily_within_groups(
    positive_source: np.ndarray, positive_target: np.ndarray, group: np.ndarray
) -> float:
    """Agreement expected if labels were independent inside each group (here, a time step).

    Pooling steps with different illicit rates raises agreement on its own; this removes that.
    """
    expected = 0.0
    for value in np.unique(group):
        rows = group == value
        p, q = positive_source[rows].mean(), positive_target[rows].mean()
        expected += rows.sum() * (p * q + (1 - p) * (1 - q))
    return float(expected / len(group))


def snowball_sample(
    start: int, node_count: int, source: np.ndarray, target: np.ndarray, size: int, seed: int
) -> np.ndarray:
    """Collect up to `size` nodes by expanding outwards from `start`, ignoring direction.

    Neighbours are visited in a seeded random order. This is an illustration, not an unbiased
    sample: well-connected nodes are over-represented.
    """
    rng = np.random.default_rng(seed)
    ends = np.concatenate([source, target])
    others = np.concatenate([target, source])
    order = np.argsort(ends, kind="stable")
    others = others[order]
    offsets = np.concatenate([[0], np.cumsum(np.bincount(ends, minlength=node_count))])

    chosen, queue = {start}, [start]
    while queue and len(chosen) < size:
        node = queue.pop(0)
        for neighbour in rng.permutation(np.unique(others[offsets[node] : offsets[node + 1]])):
            if len(chosen) == size:
                break
            if int(neighbour) not in chosen:
                chosen.add(int(neighbour))
                queue.append(int(neighbour))
    return np.array(sorted(chosen))
