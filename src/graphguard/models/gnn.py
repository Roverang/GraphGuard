"""A small GraphSAGE network that passes messages from parents to children only."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import loguniform
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler
from torch import nn

from graphguard.features.ancestry import parent_matrix

SEARCH_SPACE = {
    "hidden": [32, 64, 128],
    "layers": [1, 2],
    "dropout": [0.0, 0.2, 0.5],
    "learning_rate": loguniform(1e-3, 2e-2),
    "weight_decay": [0.0, 1e-5, 1e-3],
    "positive_weight": [1.0, 3.0, 8.0],
}
MAX_LAYERS = max(SEARCH_SPACE["layers"])
MAX_EPOCHS = 300
CHECK_EVERY = 5
PATIENCE = 40


@dataclass
class GraphData:
    """One partition. `parents` averages node values over each node's parents."""

    features: torch.Tensor
    parents: torch.Tensor
    labelled: torch.Tensor
    positive: torch.Tensor


def make_graph(features, source, target, labelled, positive) -> GraphData:
    matrix = parent_matrix(len(features), source, target).tocoo()
    indices = torch.from_numpy(np.stack([matrix.row, matrix.col]).astype(np.int64))
    values = torch.from_numpy(matrix.data.astype(np.float32))
    parents = torch.sparse_coo_tensor(
        indices, values, matrix.shape, check_invariants=True
    ).coalesce()
    return GraphData(
        torch.from_numpy(np.asarray(features, dtype=np.float32)),
        parents,
        torch.from_numpy(np.flatnonzero(labelled)),
        torch.from_numpy(np.asarray(positive, dtype=np.float32)),
    )


def relevant_nodes(
    labelled: np.ndarray, source: np.ndarray, target: np.ndarray, hops: int
) -> np.ndarray:
    """Labelled nodes and their ancestors within `hops`. Nothing else can affect the output."""
    keep = np.asarray(labelled, dtype=bool).copy()
    for _ in range(hops):
        keep[source[keep[target]]] = True
    return keep


class ParentSAGE(nn.Module):
    """Mean-aggregation GraphSAGE. With use_edges=False it is the matching no-edge control."""

    def __init__(self, inputs: int, hidden: int, layers: int, dropout: float, use_edges: bool):
        super().__init__()
        sizes = [inputs] + [hidden] * layers
        pairs = list(zip(sizes[:-1], sizes[1:], strict=True))
        self.own = nn.ModuleList(nn.Linear(a, b) for a, b in pairs)
        self.neighbours = nn.ModuleList(
            nn.Linear(a, b, bias=False) for a, b in (pairs if use_edges else [])
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, 1)

    def forward(self, graph: GraphData) -> torch.Tensor:
        state = graph.features
        for i, own in enumerate(self.own):
            update = own(state)
            if self.neighbours:
                update = update + self.neighbours[i](torch.sparse.mm(graph.parents, state))
            state = self.dropout(torch.relu(update))
        return self.output(state).squeeze(1)


def sample_settings(trials: int, seed: int) -> list[dict]:
    return list(ParameterSampler(SEARCH_SPACE, trials, random_state=seed))


def build(inputs: int, settings: dict, use_edges: bool) -> ParentSAGE:
    shape = {key: settings[key] for key in ("hidden", "layers", "dropout")}
    return ParentSAGE(inputs, use_edges=use_edges, **shape)


def predict(model: ParentSAGE, graph: GraphData) -> np.ndarray:
    """Scores for labelled transactions, in graph order."""
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(graph)[graph.labelled]).numpy().astype(np.float64)


def train(
    settings: dict, train_graph: GraphData, validation: GraphData, use_edges: bool, seed: int
):
    """Train on the training graph only and keep the epoch with the best validation AP."""
    torch.manual_seed(seed)
    model = build(train_graph.features.shape[1], settings, use_edges)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(settings["positive_weight"]))
    rows = train_graph.labelled
    truth = validation.positive[validation.labelled].numpy() > 0
    best, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimiser.zero_grad()
        loss_function(model(train_graph)[rows], train_graph.positive[rows]).backward()
        optimiser.step()
        if epoch % CHECK_EVERY == 0:
            score = average_precision_score(truth, predict(model, validation))
            if score > best:
                best, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
            elif epoch - best_epoch >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best_epoch
