"""Shared measurement, incumbent and provenance ledger for one optimization."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

import numpy as np
from mealpy import Problem

from .archive import Candidate, EliteArchive
from .budget import BudgetExhausted, EvaluationBudget
from .checkpoint import CheckpointJournal
from .problem import normalize, repair
from .result import EnsembleHistory


def improvement(old: float, new: float, sign: int) -> float:
    """Nonnegative direction-correct change, saturated at float limits."""
    return min(max(0.0, sign * (float(old) - float(new))), float(np.finfo(float).max))


@dataclass
class StageProgress:
    """Track one invocation independently from cumulative per-optimizer results."""

    patience: int | None = None
    best: Candidate | None = None
    stale: int = 0
    stopped: bool = False

    def observe(self, point: Candidate, sign: int) -> None:
        """Count consecutive calls without a new stage record."""
        if self.best is None or sign * point.fitness < sign * self.best.fitness:
            self.best = point
            self.stale = 0
        else:
            self.stale += 1


class ObjectiveEvaluator:
    """Charge actual calls and record all valid observations including partial epochs."""

    def __init__(
        self,
        problem: dict | Problem,
        budget: EvaluationBudget,
        *,
        archive_size: int = 50,
        save_history: bool = True,
        tolerance: float = 1e-10,
    ):
        self.problem = normalize(problem)
        self.budget = budget
        self.sign = 1 if self.problem.minmax == "min" else -1
        self.archive = EliteArchive(archive_size, self.problem.minmax, tolerance)
        self.history = EnsembleHistory()
        self.record = save_history
        self.best: Candidate | None = None
        self.bests: dict[str, Candidate] = {}
        self.first: dict[str, float] = {}
        self.last: dict[str, Candidate] = {}
        self.credits: dict[str, Counter] = {}
        self.context = object()
        self._lock = Lock()
        self._completed = Counter()
        self.journal: CheckpointJournal | None = None

    def register(self, name: str) -> None:
        """Register a distinct origin before execution."""
        self.budget.counts.setdefault(name, 0)
        self.credits.setdefault(
            name,
            Counter(
                improvements=0,
                improvement=0.0,
                accepted_migrants=0,
                migration_improvements=0,
                useful_aggregates=0,
            ),
        )
        if self.record:
            self.history.individual.setdefault(name, [])

    def evaluate(
        self,
        name: str,
        solution,
        ceiling: int | None = None,
        *,
        generated: bool = False,
        provenance: tuple = (),
        stage: StageProgress | None = None,
    ) -> float:
        """Evaluate an encoded point under an optional absolute per-source ceiling."""
        if (
            stage is not None
            and stage.patience is not None
            and stage.stale >= stage.patience
            and not self.budget.reason
            and (ceiling is None or self.budget.counts[name] < ceiling)
        ):
            stage.stopped = True
            raise BudgetExhausted("stage_patience")
        x = repair(self.problem, solution, generated=generated)
        restored = None
        if (
            self.journal is not None
            and not self.budget.reason
            and (ceiling is None or self.budget.counts.get(name, 0) < ceiling)
        ):
            restored = self.journal.before(name, x, provenance)
        call = self.budget.claim(name, ceiling)
        if restored is not None:
            self.record_observation(name, call, x, restored, provenance, stage)
            return restored
        try:
            value = np.asarray(self.problem.obj_func(x.copy()))
            if value.size != 1 or value.dtype.kind not in "buif" or not np.isfinite(value).all():
                raise ValueError("Objective must return a single finite real number")
            fit = float(value.item())
            if not np.isfinite(fit):
                raise ValueError("Objective is outside the range of float64")
        except Exception:
            self.record_failure(name)
            raise
        self.record_observation(name, call, x, fit, provenance, stage)
        if self.journal is not None:
            self.journal.append(name, x, provenance, fit)
        return fit

    def record_failure(self, name: str) -> None:
        """Count a failed invocation in completion order without producing an incumbent."""
        with self._lock:
            self._completed[name] += 1

    def record_observation(
        self,
        name: str,
        call: int,
        x: np.ndarray,
        fit: float,
        provenance: tuple,
        stage: StageProgress | None = None,
    ) -> None:
        """Commit a completed local or worker observation to its reserved call."""
        with self._lock:
            point = Candidate(x, fit, name, call, self.budget.elapsed, provenance, self.context)
            self.register(name)
            self.last[name] = point
            if stage is not None:
                stage.observe(point, self.sign)
            self.first.setdefault(name, fit)
            self.archive.add(point)
            self._completed[name] += 1
            local = self.bests.get(name)
            if local is None or self.sign * fit < self.sign * local.fitness:
                self.bests[name] = point
            gain = 0.0
            better = self.best is None or self.sign * fit < self.sign * self.best.fitness
            if better:
                if self.best is not None:
                    gain = improvement(self.best.fitness, fit, self.sign)
                    if provenance:
                        # A fresh measurement of an incoming point is not local search progress.
                        self.credits[name]["migration_improvements"] += 1
                    else:
                        c = self.credits[name]
                        c["improvements"] += 1
                        c["improvement"] = min(c["improvement"] + gain, float(np.finfo(float).max))
                        if name == "@aggregation":
                            c["useful_aggregates"] += 1
                self.best = point
            elif fit == self.best.fitness and name < self.best.source:
                self.best = point
            if self.record:
                # Index by completion at the coordinator, independently of claim order.
                index = sum(self._completed.values())
                self.history.global_best.append(
                    dict(
                        nfe=index,
                        fitness=self.best.fitness,
                        solution=self.best.solution,
                        elapsed=point.elapsed,
                        source=name,
                        gain=gain,
                        provenance=provenance,
                    )
                )
                self.history.individual[name].append(
                    dict(
                        nfe=index, local_nfe=self._completed[name], fitness=self.bests[name].fitness
                    )
                )

    def shared_candidates(self, source: str, *, archive: bool) -> list[Candidate]:
        """Freeze the source's published elites while other islands may be evaluating."""
        with self._lock:
            if archive:
                return [p for p in self.archive.top() if p.source == source]
            return [self.best] if self.best is not None and self.best.source == source else []

    def bind(
        self,
        name: str,
        ceiling: int | Callable[[], int | None] | None = None,
        *,
        space: Problem | None = None,
        transform: Callable | None = None,
        save_population: bool = False,
        transfers: dict | None = None,
        stage: StageProgress | None = None,
    ) -> Problem:
        """Create a run-local backend problem, optionally mapped from a latent space."""
        self.register(name)
        backend = normalize(self.problem if space is None else space)

        def objective(x):
            limit = ceiling() if callable(ceiling) else ceiling
            if transform is not None:
                return self.evaluate(name, transform(x), limit, generated=True)
            path = transfers.pop(np.asarray(x, dtype=float).tobytes(), ()) if transfers else ()
            value = self.evaluate(name, x, limit, provenance=path, stage=stage)
            if isinstance(x, np.ndarray) and x.flags.writeable:
                x[:] = self.last[name].solution
            return value

        backend.obj_func = objective
        backend.save_population = save_population
        return backend
