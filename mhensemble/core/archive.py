"""Evaluated points and bounded elite storage."""

from dataclasses import dataclass, field, replace

import numpy as np

from .budget import integer


@dataclass(frozen=True, eq=False)
class Candidate:
    """An objective observation with a per-run identity and optional migration path."""

    solution: np.ndarray
    fitness: float
    source: str
    nfe: int = 0
    elapsed: float = 0.0
    provenance: tuple[str, ...] = ()
    context: object | None = field(default=None, repr=False)

    def __post_init__(self):
        # Preserve encoded permutation indices for direct array lookup.
        dtype = (
            int
            if isinstance(self.solution, np.ndarray) and self.solution.dtype.kind == "i"
            else float
        )
        x = np.array(self.solution, dtype=dtype, copy=True)
        if x.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(self.fitness):
            raise ValueError("Expected a finite vector and scalar fitness")
        x.setflags(write=False)
        object.__setattr__(self, "solution", x)

    def evaluated_for(self, context: object) -> bool:
        """Only observations from the same run can be reused without evaluation."""
        return context is not None and context is self.context


def diverse(points: list[Candidate], k: int, quality: bool = False) -> list[Candidate]:
    """Greedy maximin subset seeded by the first point, optionally weighted by rank."""
    if k <= 0 or not points:
        return []
    x = np.array([p.solution for p in points])
    distance = np.full(len(x), np.inf)
    weights = 1 / np.arange(1, len(x) + 1) if quality else 1
    chosen = [0]
    while len(chosen) < min(k, len(points)):
        distance = np.minimum(distance, np.linalg.norm(x - x[chosen[-1]], axis=1))
        distance[chosen] = -1
        chosen.append(int(np.argmax(distance * weights)))
    return [points[i] for i in chosen]


class EliteArchive:
    """Keep the best observation per tolerance neighborhood in fitness order."""

    def __init__(self, size: int = 50, minmax: str = "min", tolerance: float = 1e-10):
        self.size = integer(size, "archive_size")
        if minmax not in ("min", "max") or tolerance < 0 or not np.isfinite(tolerance):
            raise ValueError("Invalid direction or archive tolerance")
        self.sign = 1 if minmax == "min" else -1
        self.tolerance = tolerance
        self._points: list[Candidate] = []

    def __len__(self) -> int:
        return len(self._points)

    def _key(self, point: Candidate) -> tuple[float, str]:
        # Match objective tie-breaking across sources, preserving local arrival order.
        return self.sign * point.fitness, point.source

    def add(self, point: Candidate) -> bool:
        """Return whether the incoming point enters the archive."""
        p = self._points
        if len(p) == self.size and self._key(point) >= self._key(p[-1]):
            return False
        if p:
            if point.solution.shape != p[0].solution.shape:
                raise ValueError("Inconsistent archive dimension")
            nearby = np.all(
                np.abs(np.array([q.solution for q in p]) - point.solution) <= self.tolerance, axis=1
            )
            if nearby.any():
                if self._key(point) >= self._key(p[int(np.argmax(nearby))]):
                    return False
                p[:] = [q for q, match in zip(p, nearby, strict=True) if not match]
        p.append(replace(point))
        p.sort(key=self._key)
        del p[self.size :]
        return True

    def remove(self, index: int = -1) -> Candidate:
        """Remove and return one point by fitness order."""
        return self._points.pop(index)

    def top(self, k: int | None = None) -> list[Candidate]:
        """Return up to k best points."""
        return [replace(p) for p in self._points[:k]]

    def select(self, k: int, method: str = "best", rng=None) -> list[Candidate]:
        """Select by fitness, uniform sampling without replacement or maximin distance."""
        k = min(integer(k, "k"), len(self))
        if method == "best":
            return self.top(k)
        if method == "diverse":
            return diverse(self.top(), k)
        if method == "random":
            indices = np.random.default_rng(rng).choice(len(self), k, replace=False)
            return [replace(self._points[i]) for i in indices]
        raise ValueError(f"Unknown archive selection {method!r}")
