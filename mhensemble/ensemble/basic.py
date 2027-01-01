"""Black-box portfolios, elitist combination and optimizer chaining."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..aggregation import aggregate, weights_for
from ..core.archive import Candidate, diverse
from ..core.base import Portfolio, Run
from ..core.budget import allocate, integer, normalized
from ..core.evaluator import StageProgress, improvement
from ..core.problem import continuous


def base_search(
    run: Run, total: int, ratios=None, minimum: int = 0, redistribute: bool = True
) -> None:
    """Disjoint quotas for independent solves. Serial savings flow to later stages."""
    n = len(run.names)
    weights = np.ones(n) if ratios is None else normalized(ratios, n)
    parts = allocate(total, weights, minimum)
    run.metadata["base_quotas"] = dict(zip(run.names, parts.tolist(), strict=True))
    if run.workers > 1:
        with ThreadPoolExecutor(max_workers=run.workers) as pool:
            list(pool.map(run.search, run.names, parts.tolist()))
    else:
        carry = 0
        for name, part in zip(run.names, parts, strict=True):
            amount = int(part) + carry
            run.search(name, amount)
            carry = amount - run.count(name) if redistribute else 0


@dataclass
class IndependentEnsemble(Portfolio):
    """Select the best actual evaluation across independently seeded solves."""

    allocation: str = "uniform"
    budget_ratios: Sequence[float] | None = None
    min_budget: int = 0
    redistribute: bool = True
    parallel: ClassVar[bool] = True

    def _optimize(self, run: Run) -> None:
        if self.allocation not in ("uniform", "weighted") or (
            self.allocation == "weighted" and self.budget_ratios is None
        ):
            raise ValueError("Choose uniform or weighted with budget_ratios")
        base_search(
            run, self.max_evaluations, self.budget_ratios, self.min_budget, self.redistribute
        )


@dataclass
class WeightedEnsemble(Portfolio):
    """Evaluate an aggregate of incumbent vectors and retain the best observed point."""

    weighting: str = "uniform"
    weights: Sequence[float] | None = None
    aggregation: str | Callable = "mean"
    temperature: float = 1.0
    top_k: int = 3
    budget_ratios: Sequence[float] | None = None
    min_budget: int = 0
    redistribute: bool = True
    parallel: ClassVar[bool] = True

    def _optimize(self, run: Run) -> None:
        integer(self.top_k, "top_k")
        if (
            not continuous(run.problem)
            and self.aggregation != "best"
            and not (callable(self.aggregation) and callable(getattr(run.problem, "repair", None)))
        ):
            raise ValueError("Arithmetic requires FloatVar. Provide custom aggregation and repair")
        supplied = self.weights
        if supplied is not None:
            supplied = normalized(supplied, len(run.names))
        method = "user" if supplied is not None and self.weighting == "uniform" else self.weighting
        if method in ("user", "custom") and supplied is None:
            raise ValueError("Supply user weights")
        if method not in {
            "user",
            "custom",
            "uniform",
            "fitness",
            "rank",
            "softmax",
            "improvement",
            "hybrid",
            "diversity",
        }:
            raise ValueError(f"Unknown weighting {method!r}")
        if not callable(self.aggregation) and self.aggregation not in {
            "mean",
            "best",
            "median",
            "weighted_median",
            "elite_centroid",
        }:
            raise ValueError(f"Unknown aggregation {self.aggregation!r}")
        if method == "softmax" and (not np.isfinite(self.temperature) or self.temperature <= 0):
            raise ValueError("temperature must be positive and finite")
        reserve = int(self.max_evaluations > len(run.names) and self.aggregation != "best")
        base_search(
            run,
            self.max_evaluations - reserve,
            self.budget_ratios,
            self.min_budget,
            self.redistribute,
        )
        points = sorted(run.incumbents(), key=lambda p: run.ev.sign * p.fitness)
        if not reserve or not points or run.budget.reason:
            return
        if supplied is not None:
            supplied = [supplied[run.names.index(p.source)] for p in points]
            if not any(supplied):
                run.metadata["aggregation_skipped"] = (
                    "No positively weighted solution was evaluated"
                )
                return
        gains = [improvement(run.ev.first[p.source], p.fitness, run.ev.sign) for p in points]
        w = weights_for(points, run.ev.sign, method, supplied, gains, self.temperature)
        candidate = aggregate(
            np.array([p.solution for p in points]), w, self.aggregation, self.top_k
        )
        name = "@aggregation"
        run.register(name)
        before = run.ev.best
        with run.segment(name, 1, "aggregation"):
            fit = run.ev.evaluate(name, candidate, generated=True)
            if run.ev.record:
                run.history.aggregations.append(
                    dict(
                        nfe=run.budget.nfe,
                        fitness=fit,
                        weights=dict(zip([p.source for p in points], w, strict=True)),
                        improved=run.ev.sign * fit < run.ev.sign * before.fitness,
                    )
                )


@dataclass
class SequentialEnsemble(Portfolio):
    """Chain fresh optimizers with explicit transfer and random population completion."""

    transfer: str | Callable = "best"
    top_k: int = 3
    stage_budgets: Sequence[int] | None = None
    budget_ratios: Sequence[float] | None = None
    order: Sequence[str | int] | None = None
    perturbation: float = 0.05
    redistribute: bool = True
    early_stopping: Callable | None = None
    stage_patience: int | Sequence[int | None] | None = None

    def _transfer(self, run: Run, best: Candidate, size: int):
        pop = sorted(run.population[best.source], key=lambda p: run.ev.sign * p.fitness)
        k = min(self.top_k, size)
        elites = [best] + [p for p in pop if not np.array_equal(p.solution, best.solution)]
        if callable(self.transfer):
            return self.transfer(elites, size, run.transfer)
        if self.transfer == "best":
            return [best]
        if self.transfer == "top_k":
            return elites[:k]
        if self.transfer == "population":
            return pop
        if self.transfer == "mixed":
            return elites[: min(k, max(1, size // 2))]
        if self.transfer == "diverse":
            return diverse(elites, k)
        if self.transfer == "archive":
            return run.ev.archive.top(k)
        if self.transfer in ("perturbed", "opposition"):
            if not continuous(run.problem):
                raise ValueError("Perturbation and opposition require FloatVar")
            x = np.array([p.solution for p in elites[:k]])
            lb, ub = run.problem.lb, run.problem.ub
            if self.transfer == "opposition":
                return lb + ub - x
            return x + run.transfer.normal(size=x.shape) * self.perturbation * (ub - lb)
        raise ValueError(f"Unknown transfer {self.transfer!r}")

    def _optimize(self, run: Run) -> None:
        integer(self.top_k, "top_k")
        if self.order is not None and any(
            isinstance(i, int) and not 0 <= i < len(run.names) for i in self.order
        ):
            raise ValueError("Stage index outside the optimizer list")
        if not np.isfinite(self.perturbation) or self.perturbation < 0:
            raise ValueError("perturbation must be nonnegative")
        if not callable(self.transfer) and self.transfer not in (
            "best",
            "top_k",
            "population",
            "mixed",
            "diverse",
            "archive",
            "perturbed",
            "opposition",
        ):
            raise ValueError(f"Unknown transfer {self.transfer!r}")
        if self.early_stopping is not None and not callable(self.early_stopping):
            raise ValueError("early_stopping must be a callable")
        if self.transfer in ("perturbed", "opposition") and not continuous(run.problem):
            raise ValueError("Perturbation and opposition require FloatVar")
        if self.stage_budgets is not None and self.budget_ratios is not None:
            raise ValueError("Specify stage_budgets or budget_ratios, not both")
        names = (
            run.names
            if self.order is None
            else [run.names[i] if isinstance(i, int) else i for i in self.order]
        )
        if not names or not set(names) <= set(run.names):
            raise ValueError("Use valid stage names or indices")
        n = len(names)
        patience = self.stage_patience
        if patience is None or np.isscalar(patience):
            patience = [patience] * n
        if len(patience) != n:
            raise ValueError("stage_patience must match the number of stages")
        for limit in patience:
            if limit is not None:
                integer(limit, "stage_patience")
        if self.stage_budgets is None:
            ratios = np.ones(n) if self.budget_ratios is None else normalized(self.budget_ratios, n)
            parts = allocate(self.max_evaluations, ratios)
        else:
            parts = [integer(b, "stage budget", 0) for b in self.stage_budgets]
            if len(parts) != n or sum(parts) > self.max_evaluations:
                raise ValueError("Stage budgets must fit the total and match stage count")
        for name in names[1:]:
            run.validate_transfer(run.adapters[name])
        carry = 0
        previous = None
        for index, (name, part, limit) in enumerate(zip(names, parts, patience, strict=True)):
            if run.budget.reason:
                break
            amount = int(part) + carry
            if not amount:
                continue
            starts = (
                None
                if previous is None
                else self._transfer(run, previous, run.adapters[name].pop_size)
            )
            before = run.count(name)
            progress = StageProgress(limit)
            run.search(name, amount, starts, stage=progress)
            used = run.count(name) - before
            carry = amount - used if self.redistribute else 0
            if run.ev.record:
                run.metadata.setdefault("stages", []).append(
                    dict(
                        index=index,
                        source=name,
                        requested=amount,
                        used=used,
                        patience=limit,
                        stopped=progress.stopped,
                        best=progress.best,
                    )
                )
            if progress.stopped and index == n - 1:
                run.metadata["early_stopping"] = name
            if progress.best is not None and name not in run.failed:
                previous = progress.best
                if self.early_stopping and self.early_stopping(name, run.ev.best, used):
                    run.metadata["early_stopping"] = name
                    break
