"""Thread-safe accounting at the boundary of the actual objective."""

from numbers import Integral
from threading import Lock
from time import perf_counter

import numpy as np


class BudgetExhausted(Exception):
    """Internal stop signal for exhausted time, source or ensemble budgets."""


def integer(value: int, name: str, minimum: int = 1) -> int:
    """Validate an integer setting without accepting booleans or truncating floats."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class EvaluationBudget:
    """Reserve one call at a time. Failed objective calls also consume a slot."""

    def __init__(self, max_evaluations: int, max_time: float | None = None):
        self.limit = integer(max_evaluations, "max_evaluations")
        if max_time is not None and (not np.isfinite(max_time) or max_time <= 0):
            raise ValueError("max_time must be finite and positive")
        self.max_time = max_time
        self.start = perf_counter()
        self._lock = Lock()
        self.nfe = 0
        self.counts: dict[str, int] = {}

    @property
    def elapsed(self) -> float:
        return perf_counter() - self.start

    @property
    def remaining(self) -> int:
        return self.limit - self.nfe

    @property
    def reason(self) -> str | None:
        if self.remaining == 0:
            return "max_evaluations"
        if self.max_time is not None and self.elapsed >= self.max_time:
            return "max_time"
        return None

    def extend(self, max_evaluations: int) -> None:
        """Raise an exhausted evaluation limit to a larger absolute total."""
        limit = integer(max_evaluations, "max_evaluations")
        with self._lock:
            if self.remaining or limit <= self.limit:
                raise ValueError("Extend an exhausted budget to a larger total max_evaluations")
            self.limit = limit

    def claim(self, source: str, ceiling: int | None = None) -> int:
        """Return a unique call index or stop before calling the objective."""
        with self._lock:
            count = self.counts.get(source, 0)
            if self.reason or (ceiling is not None and count >= ceiling):
                raise BudgetExhausted(self.reason or "allocation")
            self.counts[source] = count + 1
            self.nfe += 1
            return self.nfe


def normalized(weights, size: int) -> np.ndarray:
    """Normalize nonnegative finite weights even close to floating-point limits."""
    w = np.asarray(weights, dtype=float)
    if w.shape != (size,) or not np.isfinite(w).all() or np.any(w < 0) or not w.max() > 0:
        raise ValueError(f"Expected {size} finite nonnegative weights with a positive sum")
    w = w / w.max()
    return w / w.sum()


def allocate(total: int, weights, minimum: int = 0, maximum: int | None = None) -> np.ndarray:
    """Split integer calls by bounded proportional allocation and largest remainders."""
    total = integer(total, "total", 0)
    n = len(weights)
    if not n:
        raise ValueError("At least one weight is required")
    w = normalized(weights, n)
    lo = integer(minimum, "minimum", 0)
    hi = total if maximum is None else integer(maximum, "maximum", 0)
    if not lo * n <= total <= hi * n:
        raise ValueError("Infeasible minimum or maximum allocation")
    out = np.full(n, lo, dtype=int)
    while (remaining := total - out.sum()) > 0:
        free = out < hi
        scores = np.where(free, w, 0)
        if not scores.any():
            scores = free.astype(float)
        quota = scores / scores.sum() * remaining
        saturated = free & (quota >= hi - out)
        if saturated.any():
            out[saturated] = hi
            continue
        whole = np.floor(quota).astype(int)
        out += whole
        remainder = total - out.sum()
        if remainder:
            fractions = np.where(free, quota - whole, -1)
            indices = np.argsort(-fractions, kind="stable")[:remainder]
            out[indices] += 1
    return out
