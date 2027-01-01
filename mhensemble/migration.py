"""Migration snapshots, graph construction, selection and replacement policies."""

from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np

from .core.archive import Candidate, diverse
from .core.budget import integer


@dataclass(frozen=True)
class MigrationPacket:
    """An outgoing snapshot with its source's local search boundary."""

    source: str
    points: tuple[Candidate, ...]
    cycle: int
    trigger: str
    sent_nfe: int


def topology_matrix(
    topology, n: int, *, rng=None, directed: bool | None = None, edge_probability: float = 0.25
) -> np.ndarray:
    """Return a Boolean matrix with source rows and destination columns."""
    integer(n, "island count")
    rng = np.random.default_rng(rng)
    if not 0 <= edge_probability <= 1:
        raise ValueError("edge_probability must be in [0, 1]")
    edges = np.zeros((n, n), dtype=bool)
    if not isinstance(topology, str):
        a = np.asarray(topology)
        if a.shape != (n, n) or not np.isin(a, [0, 1]).all() or a.diagonal().any():
            raise ValueError("Supply a square binary adjacency matrix with zero diagonal")
        edges = a.astype(bool)
    elif topology == "fully_connected":
        edges[:] = True
    elif topology in ("ring", "bidirectional_ring", "small_world"):
        ids = np.arange(n)
        edges[ids, (ids + 1) % n] = True
        if topology == "small_world" and n > 3:
            # Newman-Watts style ring with random long-range shortcuts.
            for i in ids:
                if rng.random() < edge_probability:
                    edges[i, (i + rng.integers(2, n - 1)) % n] = True
    elif topology == "star":
        edges[0, :] = True
    elif topology == "grid":
        width = ceil(sqrt(n))
        for i in range(n):
            if i + 1 < n and (i + 1) % width:
                edges[i, i + 1] = True
            if i + width < n:
                edges[i, i + width] = True
    elif topology == "random":
        edges = rng.random((n, n)) < edge_probability
        if directed is not True:
            edges = np.triu(edges, 1)
    else:
        raise ValueError(f"Unknown topology {topology!r}")
    if directed is False or (
        isinstance(topology, str)
        and (
            topology == "bidirectional_ring"
            or (directed is None and topology in ("star", "grid", "random", "small_world"))
        )
    ):
        edges |= edges.T
    np.fill_diagonal(edges, False)
    return edges


def select_migrants(pop: list[Candidate], size: int, method, sign: int, rng) -> list[Candidate]:
    """Select evaluated candidates without replacement from one outgoing snapshot."""
    ranked = sorted(pop, key=lambda p: sign * p.fitness)
    k = min(size, len(ranked))
    if callable(method):
        selected = list(method(ranked.copy(), k, rng))
        if len(selected) > k or not all(p in ranked for p in selected):
            raise ValueError("Custom selection must return up to size existing candidates")
        return selected
    if method == "best":
        return ranked[:1]
    if method == "top_k":
        return ranked[:k]
    if method == "random":
        return [ranked[i] for i in rng.choice(len(pop), k, replace=False)]
    if method == "tournament":
        out = []
        for _ in range(k):
            ids = rng.choice(len(ranked), min(3, len(ranked)), replace=False)
            out.append(ranked.pop(min(ids)))
        return out
    if method in ("diverse", "fitness_distance"):
        return diverse(ranked, k, quality=method == "fitness_distance")
    raise ValueError(f"Unknown migration selection {method!r}")


def replacement_index(
    pop: list[Candidate], p: Candidate, method, sign: int, rng, available: set
) -> int | None:
    """Choose one eligible target, possibly rejecting a migrant."""
    ids = sorted(available)
    if callable(method):
        i = method(pop.copy(), p, ids, rng)
        if i is not None and i not in available:
            raise ValueError("Invalid replacement index")
        return i
    worst = max(ids, key=lambda i: sign * pop[i].fitness)
    if method == "worst":
        return worst
    if method == "random":
        return int(rng.choice(ids))
    if method == "only_if_better":
        return worst if sign * p.fitness < sign * pop[worst].fitness else None
    if method in ("most_similar", "diversity"):
        near = min(ids, key=lambda i: np.linalg.norm(pop[i].solution - p.solution))
        if method == "most_similar" or sign * p.fitness < sign * pop[near].fitness:
            return near
        others = np.array([a.solution for i, a in enumerate(pop) if i != worst])
        if (
            len(others)
            and np.linalg.norm(others - p.solution, axis=1).min()
            > np.linalg.norm(others - pop[worst].solution, axis=1).min()
        ):
            return worst
        return None
    raise ValueError(f"Unknown replacement {method!r}")
