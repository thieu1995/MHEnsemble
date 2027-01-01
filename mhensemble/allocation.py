"""Bounded reward transforms and online arm selection."""

from collections import deque

import numpy as np

from .aggregation import scores
from .core.budget import integer, normalized

POLICIES = (
    "epsilon_greedy",
    "decaying_epsilon_greedy",
    "ucb1",
    "ucb_tuned",
    "sliding_window_ucb",
    "discounted_ucb",
    "softmax",
    "thompson",
)


def bounded_reward(raw: float, normalization: str, scale: float) -> float:
    """Map a finite nonnegative signal to the unit interval before learning."""
    if not np.isfinite(raw) or raw < 0 or scale <= 0 or not np.isfinite(scale):
        raise ValueError("Rewards must be finite and nonnegative with a positive scale")
    if normalization == "saturating":
        return 1 / (1 + scale / raw) if raw else 0.0
    if normalization == "clip":
        return min(raw / scale, 1.0)
    if normalization == "binary":
        return float(raw > 0)
    raise ValueError("Use saturating, clip or binary normalization")


class BanditPolicy:
    """Bounded-reward bandit with explicit window and discount statistics."""

    def __init__(
        self,
        n: int,
        method: str,
        rng,
        *,
        strength: float = 2.0,
        epsilon: float = 0.1,
        temperature: float = 0.2,
        window: int = 20,
        discount: float = 0.95,
    ):
        if method not in POLICIES:
            raise ValueError(f"Unknown policy {method!r}")
        if (
            not 0 <= epsilon <= 1
            or not 0 < discount <= 1
            or not np.isfinite(strength)
            or strength < 0
        ):
            raise ValueError("Invalid exploration probability, strength or discount")
        if method == "softmax" and (not np.isfinite(temperature) or temperature <= 0):
            raise ValueError("temperature must be positive and finite")
        self.method = method
        self.strength = strength
        self.epsilon = epsilon
        self.rng = rng
        self.temperature = temperature
        self.discount = discount
        self.window = deque(maxlen=integer(window, "window"))
        self.pulls = np.zeros(n, dtype=int)
        self.counts = np.zeros(n)
        self.sums = np.zeros(n)
        self.squares = np.zeros(n)
        self.alpha = np.ones(n)
        self.beta = np.ones(n)
        self.explorations = 0
        self.last_decision = "warmup"

    @property
    def estimates(self) -> np.ndarray:
        """Empirical reward means under the current forgetting rule."""
        return np.divide(
            self.sums, self.counts, out=np.zeros_like(self.sums), where=self.counts > 0
        )

    def select(self, ids: list[int]) -> int:
        """Select one eligible arm with reproducible random exploration."""
        n = self.counts[ids]
        u = self.estimates[ids]
        t = max(1.0, self.counts.sum())
        self.last_decision = self.method
        if np.any(n == 0):
            self.last_decision = "unobserved"
            index = min(np.flatnonzero(n == 0), key=lambda j: self.pulls[ids[j]])
        elif self.method in ("epsilon_greedy", "decaying_epsilon_greedy"):
            eps = self.epsilon / (np.sqrt(t) if self.method.startswith("decaying") else 1)
            if self.rng.random() < eps:
                self.last_decision = "random"
                index = int(self.rng.integers(len(ids)))
            else:
                self.last_decision = "greedy"
                index = int(np.argmax(u))
        elif self.method == "softmax":
            index = int(self.rng.choice(len(ids), p=scores(u, "softmax", self.temperature)))
        elif self.method == "thompson":
            index = int(np.argmax(self.rng.beta(self.alpha[ids], self.beta[ids])))
        else:
            uncertainty = np.log(t) / n
            if self.method == "ucb_tuned":
                var = np.maximum(self.squares[ids] / n - u * u, 0)
                bound = np.minimum(0.25, var + np.sqrt(self.strength * uncertainty))
                bonus = np.sqrt(uncertainty * bound)
            else:
                bonus = np.sqrt(self.strength * uncertainty)
            index = int(np.argmax(u + bonus))
        self.explorations += int(u[index] < u.max())
        return ids[index]

    def update(self, arm: int, reward: float) -> None:
        """Update a bounded observation and optionally a Bernoulli posterior."""
        if not 0 <= reward <= 1:
            raise ValueError("Bandit rewards must lie in [0, 1]")
        self.pulls[arm] += 1
        if self.method == "discounted_ucb":
            for values in (self.counts, self.sums, self.squares):
                values *= self.discount
        if self.method == "sliding_window_ucb":
            if len(self.window) == self.window.maxlen:
                old, y = self.window[0]
                self.counts[old] -= 1
                self.sums[old] -= y
                self.squares[old] -= y * y
            self.window.append((arm, reward))
        self.counts[arm] += 1
        self.sums[arm] += reward
        self.squares[arm] += reward**2
        if self.method == "thompson":
            # Randomize a bounded reward to a Bernoulli observation of the same mean.
            success = self.rng.random() < reward
            self.alpha[arm] += int(success)
            self.beta[arm] += int(not success)


def adaptive_weights(
    method,
    observations: list[dict],
    previous: np.ndarray,
    exploration: float,
    learning_rate: float,
    temperature: float,
) -> np.ndarray:
    """Compute current allocation shares from past measurements only."""
    n = len(previous)
    if callable(method):
        weights = normalized(method(observations, previous.copy()), n)
    elif method == "uniform":
        weights = np.ones(n) / n
    elif method == "static":
        raw = [o["weight"] for o in observations]
        weights = normalized(raw, n) if any(raw) else np.ones(n) / n
    elif method in ("rank", "softmax"):
        weights = scores([o["quality"] for o in observations], method, temperature)
    else:
        key = "per_evaluation" if method in ("probability_matching", "adaptive_pursuit") else method
        if key not in ("improvement", "relative", "per_evaluation", "success_rate"):
            raise ValueError(f"Unknown allocation method {method!r}")
        gains = np.array([o[key] for o in observations])
        weights = normalized(gains, n) if gains.any() else np.ones(n) / n
        if method == "adaptive_pursuit":
            target = (weights == weights.max()).astype(float)
            weights = (1 - learning_rate) * normalized(
                previous if previous.any() else np.ones(n), n
            ) + learning_rate * target / target.sum()
    return (1 - exploration) * weights + exploration / n
