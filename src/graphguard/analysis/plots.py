"""Static charts for the exploratory analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator, PercentFormatter

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
LICIT, ILLICIT, UNKNOWN = "#257de0", "#f47230", "#b4b4b4"
COLOURS = {"licit": LICIT, "illicit": ILLICIT, "unknown": UNKNOWN}
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#257de0", "#efefef", "#ec4647"])

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 160,
        "figure.constrained_layout.use": True,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)
THOUSANDS = FuncFormatter(lambda value, _: f"{value:,.0f}")


def _save(figure, path: Path) -> None:
    # Leaving out the software tag keeps the file identical between runs.
    figure.savefig(path, metadata={"Software": None})
    plt.close(figure)


def class_distribution(counts: dict[str, int], path: Path) -> None:
    figure, axes = plt.subplots(figsize=(7, 2.4))
    names = ["unknown", "licit", "illicit"]
    values = [counts[name] for name in names]
    axes.barh(names[::-1], values[::-1], height=0.5, color=[COLOURS[n] for n in names[::-1]])
    for row, name in enumerate(names[::-1]):
        text = f" {counts[name]:,} ({counts[name] / sum(values):.1%})"
        axes.text(counts[name], row, text, va="center")
    axes.set_xlim(0, max(values) * 1.22)
    axes.xaxis.set_major_formatter(THOUSANDS)
    axes.grid(axis="y", visible=False)
    axes.set(title="Most training transactions have no label", xlabel="Transactions")
    _save(figure, path)


def transactions_per_step(steps: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(8, 3.2))
    axes.bar(steps.index, steps["transactions"], width=0.7, color=LICIT)
    largest = steps["transactions"].idxmax()
    count = steps.loc[largest, "transactions"]
    axes.text(largest, count * 1.01, f"{count:,}", ha="center", va="bottom")
    axes.set_ylim(0, count * 1.1)
    axes.yaxis.set_major_formatter(THOUSANDS)
    axes.grid(axis="x", visible=False)
    axes.set(title="Transactions per training time step", xlabel="Time step", ylabel="Transactions")
    _save(figure, path)


def label_availability(steps: pd.DataFrame, path: Path) -> None:
    figure, panels = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    series = [
        ("labelled_share", INK, "Labelled share of all transactions"),
        ("illicit_share_of_labelled", ILLICIT, "Illicit share of labelled transactions"),
    ]
    for axes, (column, colour, title) in zip(panels, series, strict=True):
        axes.plot(steps.index, steps[column], color=colour, marker="o", markersize=5)
        axes.set_title(title)
        axes.set_ylim(bottom=0)
        axes.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes.grid(axis="x", visible=False)
    panels[-1].set_xlabel("Time step")
    _save(figure, path)


def correlation_heatmap(correlation: pd.DataFrame, names: dict[str, str], path: Path) -> None:
    figure, axes = plt.subplots(figsize=(8.4, 7.4))
    image = axes.imshow(correlation, cmap=DIVERGING, vmin=-1, vmax=1)
    ticks = range(len(correlation))
    axes.set_xticks(ticks, correlation.columns, rotation=90)
    axes.set_yticks(ticks, [f"{names[name]}  {name}" for name in correlation.columns])
    axes.set_xticks(np.arange(-0.5, len(correlation)), minor=True)
    axes.set_yticks(np.arange(-0.5, len(correlation)), minor=True)
    axes.grid(visible=False)
    axes.grid(which="minor", color="white", linewidth=1.5)
    axes.tick_params(which="both", length=0)
    axes.spines[:].set_visible(False)
    axes.set_title("Spearman correlation between baseline features")
    figure.colorbar(image, ax=axes, shrink=0.7).outline.set_visible(False)
    _save(figure, path)


def feature_distributions(
    data: pd.DataFrame, illicit: np.ndarray, names: dict[str, str], path: Path
) -> None:
    """Cumulative distributions by class.

    Strongly skewed features are shown as distance above the training minimum on a log scale.
    """
    figure, panels = plt.subplots(6, 3, figsize=(10, 13), sharey=True)
    for axes, name in zip(panels.flat, data.columns, strict=True):
        values = data[name].to_numpy()
        skewed = values.max() - np.median(values) > 5 * values.std()
        if skewed:
            values = values - values.min()
            threshold = np.quantile(values[values > 0], 0.05)
            axes.set_xscale("symlog", linthresh=threshold)
        for label, mask in (("licit", ~illicit), ("illicit", illicit)):
            ordered = np.sort(values[mask])
            axes.step(ordered, np.arange(1, len(ordered) + 1) / len(ordered), color=COLOURS[label])
        axes.set_title(f"{name}  {names[name]}", fontsize=9)
        axes.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if skewed:
            ticks = [tick for tick in axes.get_xticks() if tick == 0 or tick > 3 * threshold]
            axes.set_xticks(ticks[:: max(1, len(ticks) // 4)])
            axes.xaxis.set_minor_locator(NullLocator())
    handles = [Line2D([], [], color=COLOURS[n], label=n) for n in ("licit", "illicit")]
    figure.legend(handles=handles, loc="outside upper left", ncols=2)
    figure.supxlabel(
        "Released value; log-scale panels show distance above the lowest value",
        color=MUTED,
        fontsize=10,
    )
    figure.supylabel("Share of the class at or below this value", color=MUTED, fontsize=10)
    _save(figure, path)


def separation_over_time(separation: pd.DataFrame, names: dict[str, str], path: Path) -> None:
    """Dumbbells of one-feature AUC in the early and late halves of training."""
    ordered = separation.sort_values("auc", ascending=True)
    rows = np.arange(len(ordered))
    figure, axes = plt.subplots(figsize=(8.4, 6.4))
    axes.hlines(rows, ordered["auc_early"], ordered["auc_late"], color=GRID, linewidth=3)
    axes.scatter(ordered["auc_early"], rows, s=55, color="#84b9f3", label="Steps 1-15", zorder=3)
    axes.scatter(ordered["auc_late"], rows, s=55, color="#0f4a96", label="Steps 16-29", zorder=3)
    axes.axvline(0.5, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    axes.set_yticks(rows, [f"{names[name]}  {name}" for name in ordered.index])
    axes.grid(axis="y", visible=False)
    axes.legend(loc="lower right")
    axes.set(
        title="How well each feature alone separates the classes",
        xlabel="AUC (0.5 = no separation; below 0.5 = illicit values tend to be lower)",
    )
    _save(figure, path)


def degree_distributions(incoming: np.ndarray, outgoing: np.ndarray, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(7, 4.4))
    series = [
        (incoming, LICIT, "In-degree (parents)"),
        (outgoing, ILLICIT, "Out-degree (children)"),
    ]
    for values, colour, label in series:
        degree, counts = np.unique(values[values > 0], return_counts=True)
        at_least = counts[::-1].cumsum()[::-1] / len(values)
        axes.plot(degree, at_least, color=colour, marker="o", markersize=4, label=label)
    axes.set(xscale="log", yscale="log")
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:g}%"))
    axes.xaxis.set_major_formatter(THOUSANDS)
    axes.legend()
    axes.set(
        title="Most transactions have few links; a few have many",
        xlabel="Links in the released training graph",
        ylabel="Share of transactions with at least this many",
    )
    _save(figure, path)


def component_sizes(full: np.ndarray, labelled: np.ndarray, path: Path) -> None:
    figure, panels = plt.subplots(1, 2, figsize=(10, 3.8))
    panels[0].bar(np.arange(1, len(full) + 1), full, width=0.7, color=LICIT)
    panels[0].yaxis.set_major_formatter(THOUSANDS)
    panels[0].grid(axis="x", visible=False)
    panels[0].set(
        title=f"All transactions: {len(full)} components",
        xlabel="Component, largest first",
        ylabel="Transactions",
    )
    size, count = np.unique(labelled, return_counts=True)
    panels[1].scatter(size, count, s=30, color=LICIT)
    panels[1].set(xscale="log", yscale="log")
    for axis in (panels[1].xaxis, panels[1].yaxis):
        axis.set_major_formatter(THOUSANDS)
    panels[1].set(
        title=f"Labelled transactions only: {len(labelled):,} components",
        xlabel="Transactions in component",
        ylabel="Number of components",
    )
    _save(figure, path)


def build_graph(node_count: int, source: np.ndarray, target: np.ndarray) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(range(node_count))
    graph.add_edges_from(zip(source.tolist(), target.tolist(), strict=True))
    return graph


def graph_layout(node_count: int, source: np.ndarray, target: np.ndarray) -> dict:
    """Position for each node, using a deterministic force-directed layout."""
    return nx.kamada_kawai_layout(build_graph(node_count, source, target).to_undirected())


def sampled_graph(
    labels: list[str],
    source: np.ndarray,
    target: np.ndarray,
    step: int,
    layout: dict,
    seed: int,
    path: Path,
) -> None:
    graph = build_graph(len(labels), source, target)
    figure, axes = plt.subplots(figsize=(8, 7))
    nx.draw_networkx_edges(
        graph, layout, ax=axes, edge_color="#9c9c9c", width=0.8, arrowsize=7, node_size=60
    )
    for name in ("unknown", "licit", "illicit"):
        nodes = [i for i, label in enumerate(labels) if label == name]
        nx.draw_networkx_nodes(
            graph,
            layout,
            nodes,
            node_size=60,
            node_color=COLOURS[name],
            edgecolors="white",
            ax=axes,
        )
    present = [name for name in ("illicit", "licit", "unknown") if name in labels]
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=8, color=COLOURS[name], label=name)
        for name in present
    ]
    axes.legend(handles=handles, loc="upper left")
    axes.set_title(f"{len(labels)} linked transactions from time step {step} (seed {seed})")
    axes.axis("off")
    _save(figure, path)
