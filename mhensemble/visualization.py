"""Lazy Matplotlib plotting helpers. All functions return (figure, axes)."""

from collections import Counter
from collections.abc import Mapping
from functools import wraps
from inspect import signature

import numpy as np

from .analysis import contributions


def _figure(draw):
    """Provide common axes, palette, export and scale options."""

    @wraps(draw)
    def plot(data, *, ax=None, figsize=(8, 4.5), colors=None, log=False, path=None, **kwargs):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=figsize, layout="constrained")
        fig = ax.figure
        if colors is not None:
            colors = [colors] if isinstance(colors, str) else colors
            ax.set_prop_cycle(color=colors)
        draw(data, ax, colors, **kwargs)
        if log:
            lo, _ = ax.get_ylim()
            ax.set_yscale("symlog" if lo <= 0 else "log")
        if path is not None:
            fig.savefig(path, bbox_inches="tight")
        return fig, ax

    plot.__signature__ = signature(plot, follow_wrapped=False)
    return plot


def _require(rows):
    if not rows:
        raise ValueError("No matching events recorded. Enable save_history and check the strategy")


@_figure
def plot_convergence(data, ax, colors):
    """Plot an ensemble's best observed objective after each call."""
    _require(data.history.global_best)
    ax.step([e["nfe"] for e in data.history.global_best], data.convergence, where="post")
    ax.set(xlabel="Completed objective calls", ylabel="Incumbent fitness")


@_figure
def plot_individual(data, ax, colors):
    """Compare optimizers by their own cumulative objective counts."""
    _require(data.history.individual)
    for k, events in data.history.individual.items():
        if events:
            ax.step(
                [e["local_nfe"] for e in events],
                [e["fitness"] for e in events],
                where="post",
                label=k,
            )
    ax.set(xlabel="Calls per optimizer", ylabel="Individual best fitness")
    ax.legend()


@_figure
def plot_comparison(data, ax, colors):
    """Compare labeled results in cumulative evaluations without extrapolation."""
    for label, result in data.items():
        _require(result.history.global_best)
        ax.step(
            [e["nfe"] for e in result.history.global_best],
            result.convergence,
            where="post",
            label=label,
        )
    ax.set(xlabel="Completed objective calls", ylabel="Incumbent fitness")
    ax.legend()


def _bars(ax, values, ylabel, colors):
    _require(values)
    ax.bar(list(values), list(values.values()), **({"color": colors} if colors else {}))
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)


@_figure
def plot_contributions(data, ax, colors, metric="improvements"):
    """Plot one measure of descriptive attribution."""
    _bars(ax, contributions(data, metric), metric.replace("_", " ").capitalize(), colors)


@_figure
def plot_allocation(data, ax, colors):
    """Show cumulative actual calls stacked by source."""
    rows = data.history.global_best
    _require(rows)
    names = list(data.optimizer_evaluations)
    series = [np.cumsum([e["source"] == name for e in rows]) for name in names]
    ax.stackplot([e["nfe"] for e in rows], *series, labels=names, colors=colors)
    ax.set(xlabel="Completed objective calls", ylabel="Calls by source")
    ax.legend(loc="upper left")


@_figure
def plot_diversity(data, ax, colors):
    """Compare mean coordinate deviations from population medians."""
    rows = data.history.diversity
    _require(rows)
    for name in data.optimizer_evaluations:
        points = [e for e in rows if e["source"] == name]
        if points:
            ax.plot(
                [p["nfe"] for p in points], [p["diversity"] for p in points], marker=".", label=name
            )
    ax.set(xlabel="Objective calls", ylabel="Population diversity")
    ax.legend()


@_figure
def plot_migration(data, ax, colors):
    """Count accepted migrants per exchange cycle, including zero-acceptance events."""
    rows = data.migration_history
    _require(rows)
    counts = Counter()
    for e in rows:
        counts[e["cycle"]] += int(e["accepted"])
    _bars(ax, counts, "Accepted migrants", colors)
    ax.set_xlabel("Cycle")


@_figure
def plot_topology(data, ax, colors):
    """Draw directed edges from the stored adjacency matrix."""
    a = data.metadata.get("topology")
    if a is None:
        raise ValueError("Result has no topology")
    labels = list(data.metadata["optimizers"])
    theta = 2 * np.pi * np.arange(len(a)) / len(a)
    pos = np.column_stack([np.cos(theta), np.sin(theta)])
    palette = colors or ["#245e78", "#709d87"]
    for i, j in zip(*np.nonzero(a), strict=True):
        ax.annotate(
            "",
            xy=pos[j],
            xytext=pos[i],
            arrowprops=dict(
                arrowstyle="-|>",
                color=palette[-1],
                shrinkA=16,
                shrinkB=16,
                connectionstyle="arc3,rad=0.12",
            ),
        )
    for i, label in enumerate(labels):
        ax.text(
            *pos[i],
            label,
            color="white",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=.45", fc=palette[i % len(palette)], ec="none"),
        )
    ax.set(xlim=(-1.6, 1.6), ylim=(-1.3, 1.3))
    ax.axis("off")


@_figure
def plot_selection(data, ax, colors):
    """Count recorded optimizer selections."""
    _bars(ax, Counter(e["source"] for e in data.history.selections), "Selections", colors)


@_figure
def plot_rewards(data, ax, colors):
    """Plot observed bounded rewards at selection completion."""
    rows = [e for e in data.history.selections if "reward" in e]
    _require(rows)
    for k in data.optimizer_evaluations:
        points = [e for e in rows if e["source"] == k]
        if points:
            ax.plot([e["nfe"] for e in points], [e["reward"] for e in points], "o-", label=k)
    ax.set(xlabel="Objective calls", ylabel="Reward", ylim=(-0.05, 1.05))
    ax.legend()


@_figure
def plot_fitness(data, ax, colors):
    """Compare final fitness values across labeled runs or optimizers."""
    runs = data if isinstance(data, Mapping) else data.optimizer_results
    _bars(ax, {k: r.fitness for k, r in runs.items()}, "Best fitness", colors)


@_figure
def plot_runtime(data, ax, colors):
    """Compare elapsed seconds across labeled runs or sources."""
    values = (
        {k: r.runtime for k, r in data.items()}
        if isinstance(data, Mapping)
        else data.optimizer_runtimes
    )
    _bars(ax, values, "Runtime (seconds)", colors)
