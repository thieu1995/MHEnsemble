"""Direction-aware solution weights and aggregation in encoded coordinates."""

from collections.abc import Callable

import numpy as np

from .core.archive import Candidate
from .core.budget import normalized


def scores(values, method: str = "rank", temperature: float = 1.0) -> np.ndarray:
    """Convert larger-is-better utilities into weights, treating ties identically."""
    u = np.asarray(values, dtype=float)
    if not np.isfinite(u).all():
        raise ValueError("Utilities must be finite")
    if method == "rank":
        ranks = 1 + np.sum(u[:, None] < u, axis=1)
        w = 1 / ranks
    elif method == "fitness":
        scaled = u / max(float(np.abs(u).max()), np.finfo(float).tiny)
        w = scaled - scaled.min()
    elif method == "softmax":
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        with np.errstate(over="ignore", under="ignore"):
            w = np.exp((u - u.max()) / temperature)
    else:
        raise ValueError(f"Unknown weighting {method!r}")
    return normalized(w if w.any() else np.ones(len(w)), len(w))


def weights_for(
    points: list[Candidate],
    sign: int,
    method: str,
    weights=None,
    gains=None,
    temperature: float = 1.0,
) -> np.ndarray:
    """Compute nonnegative solution weights with a uniform fallback for ties."""
    n = len(points)
    u = -sign * np.array([p.fitness for p in points])
    if method == "uniform":
        return np.full(n, 1 / n)
    if method in ("user", "custom"):
        return normalized(weights, n)
    if method == "improvement":
        return normalized(gains, n) if np.any(gains) else np.full(n, 1 / n)
    if method in ("diversity", "hybrid"):
        x = np.array([p.solution for p in points])
        x = x / max(1.0, np.abs(x).max())
        distances = np.linalg.norm(x - x.mean(axis=0), axis=1)
        w = normalized(distances, n) if distances.any() else np.full(n, 1 / n)
        return w if method == "diversity" else (w + scores(u)) / 2
    return scores(u, method, temperature)


def aggregate(x: np.ndarray, w: np.ndarray, method: str | Callable, top_k: int = 3) -> np.ndarray:
    """Combine fitness-ordered rows. Callbacks receive the matrix and aligned weights."""
    if callable(method):
        return method(x.copy(), w.copy())
    if method == "mean":
        return w @ x
    if method == "median":
        return np.median(x, axis=0)
    if method == "weighted_median":
        order = np.argsort(x, axis=0)
        at = np.argmax(np.cumsum(w[order], axis=0) >= 0.5, axis=0)
        cols = np.arange(x.shape[1])
        return x[order[at, cols], cols]
    if method == "elite_centroid":
        return x[:top_k].mean(axis=0)
    if method == "best":
        return x[0].copy()
    raise ValueError(f"Unknown aggregation {method!r}")


def simplex(w: np.ndarray) -> np.ndarray:
    """Project finite coordinates onto the unit simplex along the last axis."""
    w = np.asarray(w, dtype=float)
    u = np.sort(w, axis=-1)[..., ::-1]
    thresholds = (u.cumsum(axis=-1) - 1) / np.arange(1, w.shape[-1] + 1)
    rho = (u > thresholds).sum(axis=-1, keepdims=True) - 1
    return np.maximum(w - np.take_along_axis(thresholds, rho, axis=-1), 0.0)
