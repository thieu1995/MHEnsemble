"""Adaptive budget schedules, online selection and supervised trajectory features."""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..allocation import BanditPolicy, adaptive_weights, bounded_reward
from ..core.base import Run, diversity
from ..core.budget import allocate, integer, normalized
from ..core.evaluator import improvement
from .engine import Engine, IterativeEnsemble


def relative(gain: float, previous: float) -> float:
    """Relative improvement with a denominator floor near zero."""
    return min(gain / max(abs(previous), 1e-12), float(np.finfo(float).max))


class Trajectories:
    """Keep bounded per-arm measurement windows separately from optional output history."""

    def __init__(self, run: Run, window: int):
        self.r = run
        self.engine = Engine(run)
        self.records = {k: deque(maxlen=integer(window, "window")) for k in run.names}
        self.stale = dict.fromkeys(run.names, 0)

    def quality(self, k: str) -> float:
        return -self.r.ev.sign * self.r.ev.bests[k].fitness

    def rank(self, k: str) -> float:
        others = [j for j in self.r.ev.bests if j != k]
        if not others:
            return 1.0
        return float(
            np.mean(
                [
                    float(self.quality(k) > self.quality(j))
                    + 0.5 * (self.quality(k) == self.quality(j))
                    for j in others
                ]
            )
        )

    def pull(self, k: str, amount: int, *, reserve: int = 0) -> dict | None:
        r = self.r
        before = r.ev.bests.get(k)
        prev_global = r.ev.best
        old_pop = r.population.get(k)
        cost = self.engine.advance(k, amount, reserve=reserve)
        if not cost or k in r.failed:
            return None
        y0 = before.fitness if before else r.ev.first[k]
        gain = improvement(y0, r.ev.bests[k].fitness, r.ev.sign)
        global_gain = improvement(
            prev_global.fitness if prev_global else y0, r.ev.best.fitness, r.ev.sign
        )
        pop = r.population[k]
        mean_gain = 0.0
        if pop and old_pop:
            mean_gain = r.ev.sign * (
                np.mean([p.fitness for p in old_pop]) - np.mean([p.fitness for p in pop])
            )
        event = dict(
            source=k,
            nfe=r.budget.nfe,
            requested=amount,
            used=cost,
            improvement=gain,
            relative=relative(gain, y0),
            per_evaluation=gain / cost,
            success_rate=float(gain > 0),
            global_best=global_gain,
            rank=self.rank(k),
            mean_improvement=mean_gain,
        )
        self.records[k].append(event)
        self.stale[k] = 0 if gain > 0 else self.stale[k] + 1
        if r.ev.record:
            r.history.selections.append(event)
        return event

    def stats(self, k: str, alpha: float | None = None) -> dict:
        history = self.records[k]
        weights = None if alpha is None else (1 - alpha) ** np.arange(len(history) - 1, -1, -1)
        return {
            field: float(np.average([e[field] for e in history], weights=weights))
            for field in (
                "improvement",
                "relative",
                "per_evaluation",
                "success_rate",
                "mean_improvement",
            )
        }

    def features(self, k: str) -> np.ndarray:
        """Features observed strictly before the next scheduled interval."""
        r = self.r
        stats = self.stats(k)
        pop = r.population[k]
        x = np.array([p.solution for p in pop])
        diameter = max(np.linalg.norm(x - row, axis=1).max() for row in x)
        elite = r.ev.bests[k].solution
        distances = [np.linalg.norm(elite - p.solution) for j, p in r.ev.bests.items() if j != k]
        rewards = [e["per_evaluation"] for e in self.records[k]]
        return np.array(
            [
                self.records[k][-1]["improvement"],
                stats["mean_improvement"],
                np.std([p.fitness for p in pop]),
                diversity(pop),
                diameter,
                self.stale[k],
                stats["success_rate"],
                r.budget.remaining,
                self.rank(k),
                min(distances, default=0.0),
                np.mean(rewards),
                np.std(rewards),
                *[float(k == j) for j in r.names],
            ]
        )


def warm_targets(t: Trajectories, amount: int) -> dict[str, int]:
    """Fund nominal initializations first and apportion any remaining shortfall."""
    initial = np.array(list(t.engine.initial.values()))
    missing = np.maximum(amount - initial, 0)
    available = t.r.budget.remaining - int(initial.sum())
    if missing.sum() > available:
        missing = allocate(available, missing)
    return dict(zip(t.r.names, (initial + missing).tolist(), strict=True))


def outstanding(t: Trajectories, targets: dict[str, int], name: str) -> int:
    """Protect calls promised to other eligible arms across native epoch boundaries."""
    return sum(max(0, targets[k] - t.r.count(k)) for k in t.engine.active() if k != name)


def warm_start(t: Trajectories, amount: int) -> None:
    """Fund initialization for every arm first, then top up to the requested warm-up."""
    r = t.r
    targets = warm_targets(t, amount)
    r.metadata["warmup_targets"] = targets
    for phase in (t.engine.initial, targets):
        for k in t.engine.active():
            calls = phase[k] - r.count(k)
            if calls > 0:
                t.pull(k, calls, reserve=outstanding(t, targets, k))
    r.metadata["warmup_truncated"] = bool(
        r.metadata.get("partial_initialization") or any(r.count(k) < amount for k in r.names)
    )


@dataclass
class AdaptiveEnsemble(IterativeEnsemble):
    """Recompute a bounded integer allocation at each evaluation interval."""

    allocation: str | Callable = "per_evaluation"
    weights: Sequence[float] | None = None
    allocation_interval: int = 100
    min_allocation: int = 1
    max_allocation: int | None = None
    warmup_budget: int = 20
    window: int = 5
    ema: float | None = None
    exploration: float = 0.05
    learning_rate: float = 0.2
    temperature: float = 1.0
    stagnation: int | None = None

    def _optimize(self, run: Run) -> None:
        interval = integer(self.allocation_interval, "allocation_interval")
        warmup = integer(self.warmup_budget, "warmup_budget")
        n = len(run.names)
        if (
            not 0 <= self.exploration <= 1
            or not 0 < self.learning_rate <= 1
            or (self.ema is not None and not 0 < self.ema <= 1)
        ):
            raise ValueError("Invalid smoothing or exploration parameter")
        if self.stagnation is not None:
            integer(self.stagnation, "stagnation")
        allocate(interval, np.ones(n), self.min_allocation, self.max_allocation)
        if not callable(self.allocation) and self.allocation not in (
            "uniform",
            "static",
            "rank",
            "softmax",
            "improvement",
            "relative",
            "per_evaluation",
            "success_rate",
            "probability_matching",
            "adaptive_pursuit",
        ):
            raise ValueError(f"Unknown allocation method {self.allocation!r}")
        if self.allocation == "softmax" and (
            not np.isfinite(self.temperature) or self.temperature <= 0
        ):
            raise ValueError("temperature must be positive and finite")
        if self.allocation == "static" and self.weights is None:
            raise ValueError("Static allocation requires weights")
        weights = normalized(self.weights if self.weights is not None else np.ones(n), n)
        static = dict(zip(run.names, weights, strict=True))
        previous = dict.fromkeys(run.names, 1 / n)
        t = Trajectories(run, self.window)
        warm_start(t, warmup)
        debt = dict.fromkeys(run.names, 0)
        while names := t.engine.active():
            observations = [
                dict(
                    t.stats(k, self.ema),
                    quality=t.quality(k),
                    weight=static[k],
                    stagnation=t.stale[k],
                    source=k,
                )
                for k in names
            ]
            shares = adaptive_weights(
                self.allocation,
                observations,
                np.array([previous[k] for k in names]),
                self.exploration,
                self.learning_rate,
                self.temperature,
            )
            if self.stagnation and min(t.stale[k] for k in names) >= self.stagnation:
                shares = np.ones(len(names)) / len(names)
            previous.update(zip(names, shares, strict=True))
            total = min(
                interval, run.budget.remaining, (self.max_allocation or interval) * len(names)
            )
            minimum = min(self.min_allocation, total // len(names))
            parts = allocate(total, shares, minimum, self.max_allocation)
            for k, q in zip(names, parts, strict=True):
                if run.budget.reason:
                    break
                # Carry whole-epoch overspend forward rather than truncating native state.
                requested = int(q) - debt[k]
                if requested <= 0:
                    debt[k] = -requested
                    continue
                event = t.pull(k, requested)
                if event:
                    debt[k] = max(0, event["used"] - requested)
                    event["share"] = previous[k]
        t.engine.finish()


@dataclass
class BanditEnsemble(IterativeEnsemble):
    """Select an optimizer for each interval using bounded observed rewards."""

    policy: str = "ucb1"
    reward: str = "per_evaluation"
    normalization: str = "saturating"
    reward_scale: float = 1.0
    selection_interval: int = 50
    warmup_pulls: int = 1
    exploration_strength: float = 2.0
    epsilon: float = 0.1
    discount: float = 0.95
    window: int = 20
    temperature: float = 0.2

    def _optimize(self, run: Run) -> None:
        interval = integer(self.selection_interval, "selection_interval")
        warm = integer(self.warmup_pulls, "warmup_pulls")
        key = {"absolute": "improvement", "binary": "success_rate"}.get(self.reward, self.reward)
        if key not in (
            "improvement",
            "relative",
            "per_evaluation",
            "success_rate",
            "global_best",
            "rank",
        ):
            raise ValueError("Unknown reward")
        bounded_reward(0.0, self.normalization, self.reward_scale)
        policy = BanditPolicy(
            len(run.names),
            self.policy,
            run.policy,
            strength=self.exploration_strength,
            epsilon=self.epsilon,
            temperature=self.temperature,
            discount=self.discount,
            window=self.window,
        )
        t = Trajectories(run, self.window)
        targets = warm_targets(t, interval)
        run.metadata["warmup_targets"] = targets
        truncated = any(q < interval for q in targets.values())
        while names := t.engine.active():
            ids = [run.names.index(k) for k in names]
            i = min(ids, key=lambda j: policy.pulls[j])
            amount = interval
            reserve = 0
            if policy.pulls[i] < warm:
                policy.last_decision = "warmup"
                if not policy.pulls[i]:
                    amount = targets[run.names[i]]
                    reserve = outstanding(t, targets, run.names[i])
                    if not amount:
                        # All assigned calls may already belong to other arms.
                        amount = 1
            else:
                i = policy.select(ids)
            event = t.pull(run.names[i], amount, reserve=reserve)
            if event:
                if policy.last_decision == "warmup" and event["used"] < interval:
                    truncated = True
                norm = "clip" if key in ("rank", "success_rate") else self.normalization
                y = bounded_reward(
                    event[key], norm, 1 if key in ("rank", "success_rate") else self.reward_scale
                )
                policy.update(i, y)
                event.update(
                    reward=y,
                    decision=policy.last_decision,
                    pulls=policy.pulls.copy(),
                    estimates=policy.estimates.copy(),
                )
        run.metadata["bandit"] = dict(
            pulls=policy.pulls,
            estimates=policy.estimates,
            non_greedy_selections=policy.explorations,
            warmup_truncated=truncated
            or bool(run.metadata.get("partial_initialization"))
            or bool(np.any(policy.pulls < warm)),
        )
        t.engine.finish()


@dataclass
class LearnedEnsemble(IterativeEnsemble):
    """Select by predicted next-interval gain per call from a fitted regressor."""

    estimator: Any = None
    selection: str = "dynamic"
    selection_interval: int = 50
    warmup_budget: int = 20
    window: int = 5

    def fit(self, X, y) -> "LearnedEnsemble":
        """Fit only on explicitly provided offline trajectories."""
        if not hasattr(self.estimator, "fit"):
            raise ValueError("Supply a regressor with fit and predict")
        self.estimator.fit(np.asarray(X), np.asarray(y))
        return self

    def predict(self, X) -> np.ndarray:
        """Predict one utility per eligible arm."""
        if not hasattr(self.estimator, "predict"):
            raise ValueError("Supply a trained estimator with predict")
        y = np.asarray(self.estimator.predict(np.asarray(X)), dtype=float)
        if y.shape != (len(X),) or not np.isfinite(y).all():
            raise ValueError("Expected one finite prediction per optimizer")
        return y

    def collect_training_data(self, problem) -> tuple[np.ndarray, np.ndarray, int]:
        """Use balanced round-robin exploration. Return features, labels and call cost."""
        from ..adapters.base import resolve

        self.validate_parameters()
        run = Run(self, problem, resolve(self.optimizers))
        rows, labels = self._schedule(run, training=True)
        if not rows:
            raise ValueError("Increase training budget beyond warm-up")
        return np.array(rows), np.array(labels), run.budget.nfe

    def _optimize(self, run: Run) -> None:
        self._schedule(run, training=False)

    def _schedule(self, run: Run, training: bool) -> tuple[list, list]:
        if self.selection not in ("offline", "dynamic"):
            raise ValueError("Use offline or dynamic selection")
        interval = integer(self.selection_interval, "selection_interval")
        t = Trajectories(run, self.window)
        warm_start(t, integer(self.warmup_budget, "warmup_budget"))
        rows, labels = [], []
        chosen = None
        while names := t.engine.active():
            predictions = None
            if training:
                chosen = min(names, key=run.count)
            elif chosen not in names or self.selection == "dynamic":
                predictions = self.predict([t.features(k) for k in names])
                chosen = names[int(np.argmax(predictions))]
            features = t.features(chosen)
            event = t.pull(chosen, interval)
            if event:
                event.update(features=features, predictions=predictions, eligible=names)
                if training:
                    rows.append(features)
                    labels.append(event["per_evaluation"])
        t.engine.finish()
        return rows, labels
