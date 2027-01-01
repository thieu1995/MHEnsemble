"""Estimator API and the isolated execution state of a single solve."""

import logging
import os
import platform
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from pathlib import Path
from time import perf_counter
from typing import Any, ClassVar

import mealpy
import numpy as np

from .._version import __version__
from ..adapters.base import MealpyAdapter, OptimizerAdapter, make_adapter, resolve
from ..adapters.step import MealpyStepAdapter
from .archive import Candidate
from .budget import BudgetExhausted, EvaluationBudget, integer
from .checkpoint import CheckpointJournal, IslandCheckpointJournal
from .evaluator import ObjectiveEvaluator, StageProgress
from .problem import normalize, repair
from .result import EnsembleHistory, EnsembleResult, serializable

logger = logging.getLogger(__name__)


def diversity(points: list[Candidate]) -> float:
    """Mean absolute deviation from the coordinate-wise population median."""
    x = np.array([p.solution for p in points])
    return float(np.mean(np.abs(x - np.median(x, axis=0))))


class WorkerLostError(RuntimeError):
    """A worker lost contact with the ledger and accounting cannot be verified."""


class Run:
    """Own all mutable optimization state. Never reuse across solves."""

    def __init__(
        self,
        config: "BaseEnsemble",
        problem,
        adapters: dict[str, OptimizerAdapter],
        *,
        evaluator: ObjectiveEvaluator | None = None,
        entropy: int | None = None,
    ):
        self.config = config
        self.adapters = adapters
        self.ev = evaluator or ObjectiveEvaluator(
            problem,
            EvaluationBudget(config.max_evaluations, config.max_time),
            archive_size=config.archive_size,
            save_history=config.save_history,
            tolerance=config.archive_tolerance,
        )
        self.budget = self.ev.budget
        self.problem = self.ev.problem
        self.history = self.ev.history
        self.names = list(adapters)
        root = np.random.SeedSequence(config.seed if entropy is None else entropy)
        migration, allocation, transfer, topology, base = root.spawn(5)
        self.rng = np.random.default_rng(migration)
        self.policy = np.random.default_rng(allocation)
        self.transfer = np.random.default_rng(transfer)
        self.topology = np.random.default_rng(topology)
        self.streams = {
            k: v
            for k, v in zip(
                [*adapters, "@final", "@aggregation"], base.spawn(len(adapters) + 2), strict=True
            )
        }
        self.population: dict[str, list[Candidate]] = {}
        self._intervals: dict[str, list[dict]] = {}
        self.last_stop: dict[str, str | None] = {}
        self.times = {}
        self.failed = set()
        self.workers = min(config.n_jobs, os.cpu_count() or 1, len(adapters))
        if self.workers > 1 and not all(a.parallel_safe for a in adapters.values()):
            raise ValueError("All adapters must declare parallel_safe for concurrent runs")
        self.metadata = dict(
            python=platform.python_version(),
            mealpy=mealpy.__version__,
            mhensemble=__version__,
            seed=config.seed,
            entropy=root.entropy,
            execution_mode=config.execution_mode,
            workers=self.workers,
            max_evaluations=config.max_evaluations,
            max_time=config.max_time,
            ensemble=type(config).__name__,
            parameters=serializable(
                {
                    k: v
                    for k, v in config.get_params().items()
                    if k not in {"optimizers", "base_optimizers", "final_optimizer", "estimator"}
                }
            ),
            optimizers={},
            errors={},
            seeds={},
        )
        for name, adapter in adapters.items():
            self.register(name, adapter)
        self.sampler = normalize(self.problem)
        self.sampler.set_seed(int(self.transfer.integers(2**32)))
        self.restart_samplers = {}
        if config.execution_mode == "restart":
            for name, stream in zip(self.names, transfer.spawn(len(self.names)), strict=True):
                sampler = normalize(self.problem)
                sampler.set_seed(int(stream.generate_state(1)[0]))
                self.restart_samplers[name] = sampler

    def register(self, name: str, adapter: OptimizerAdapter | None = None) -> None:
        self.ev.register(name)
        self.times[name] = 0.0
        self.metadata["seeds"][name] = []
        if isinstance(adapter, MealpyAdapter):
            adapter.configure_problem(self.problem)
        if adapter is not None and self.config.execution_mode == "stateful":
            # Fail before any objective calls, including for a stacking refiner.
            MealpyStepAdapter(adapter)
        if adapter:
            self.metadata["optimizers"][name] = serializable(adapter.configuration())

    def seed(self, name: str) -> int:
        seed = int(self.streams[name].spawn(1)[0].generate_state(1)[0])
        self.metadata["seeds"][name].append(seed)
        return seed

    def count(self, name: str) -> int:
        return self.budget.counts[name]

    def validate_transfer(self, adapter: OptimizerAdapter) -> None:
        """Validate the transfer path before spending calls on upstream stages."""
        if adapter.supports_starts:
            return
        if self.config.native_transfer != "inject" or not isinstance(adapter, MealpyAdapter):
            raise ValueError(
                "Restart or staged transfer requires starting-solution support. "
                "For a registered native initializer use native_transfer='inject' "
                "with stateful stages or restart execution."
            )
        MealpyStepAdapter(adapter)

    def starts(self, name: str, points, size: int) -> np.ndarray | None:
        """Truncate in supplied order, then complete with independent random samples."""
        if points is None:
            return None
        sampler = self.restart_samplers.get(name, self.sampler)
        x = [
            repair(sampler, p.solution if isinstance(p, Candidate) else p, generated=True)
            for p in list(points)[:size]
        ]
        x.extend(sampler.generate_solution() for _ in range(size - len(x)))
        return np.array(x)

    def incumbents(self) -> list[Candidate]:
        """Read successful base observations in specification order after a barrier."""
        return [self.ev.bests[k] for k in self.names if k in self.ev.bests]

    def begin_interval(self, name: str) -> None:
        """Defer result and population history until this worker publishes."""
        self._intervals[name] = []
        self.ev.begin_interval(name)

    def publish_interval(self, name: str, *, partial: bool = False) -> None:
        """Expose one completed interval to the migration policy and event log."""
        self.ev.publish_interval(name)
        for allocation in self._intervals.pop(name):
            allocation["nfe"] = self.ev.visible_nfe
            if allocation["stop"] in ("allocation", "max_evaluations"):
                # Other in-flight calls can exhaust the physical budget sooner.
                allocation["stop"] = (
                    "max_evaluations" if self.ev.visible_nfe == self.budget.limit else "allocation"
                )
            self.history.allocations.append(allocation)
        if not partial and name not in self.failed and name in self.population:
            self.observe(name, self.population[name])

    def observe(self, name: str, pop: list[Candidate]) -> None:
        self.population[name] = pop
        if pop and self.ev.record and name not in self._intervals:
            self.history.diversity.append(
                dict(nfe=self.ev.visible_nfe, source=name, diversity=diversity(pop))
            )
            if self.config.save_population:
                self.history.populations.append(
                    dict(
                        nfe=self.ev.visible_nfe,
                        source=name,
                        population=np.array([p.solution for p in pop]),
                    )
                )

    @contextmanager
    def segment(self, name: str, requested: int, kind: str):
        """Time one slice and distinguish local allocation stops from optimizer errors."""
        before = self.count(name)
        start = perf_counter()
        stop = None
        try:
            yield
        except BudgetExhausted as exc:
            stop = str(exc)
        except WorkerLostError:
            raise
        except Exception as exc:
            if self.config.error_policy == "raise":
                raise
            self.failed.add(name)
            self.metadata["errors"][name] = f"{type(exc).__name__}: {exc}"
            logger.warning("Disabling %s after %s", name, exc)
            stop = "error"
        finally:
            self.last_stop[name] = stop
            self.times[name] += perf_counter() - start
            if self.ev.record:
                self._intervals.get(name, self.history.allocations).append(
                    dict(
                        source=name,
                        nfe=self.ev.visible_nfe,
                        requested=requested,
                        used=self.count(name) - before,
                        kind=kind,
                        stop=stop,
                    )
                )

    def search(
        self,
        name: str,
        amount: int,
        points=None,
        *,
        adapter=None,
        space=None,
        transform=None,
        stage: StageProgress | None = None,
    ):
        """Run one fresh stage under an absolute call ceiling."""
        if amount <= 0 or self.budget.reason or name in self.failed:
            return
        backend = make_adapter(adapter or self.adapters[name])
        inject = points is not None and not backend.supports_starts
        if inject:
            self.validate_transfer(backend)
            rows = list(points)
            if self.config.execution_mode == "restart":
                # In a short restart, measure incoming migrants before returning residents.
                rows.sort(key=lambda p: not bool(p.provenance))
            rows = rows[: backend.pop_size]
        starts = None if inject else self.starts(name, points, backend.pop_size)
        transfers = {}
        if starts is not None and self.config.execution_mode == "restart":
            for row, point in zip(starts, points, strict=False):
                if isinstance(point, Candidate) and point.provenance:
                    transfers[np.asarray(row, dtype=float).tobytes()] = point.provenance
        ceiling = self.count(name) + amount
        problem = self.ev.bind(
            name,
            ceiling,
            space=space,
            transform=transform,
            save_population=self.config.save_population,
            transfers=transfers,
            stage=stage,
        )
        stepped = self.config.execution_mode == "stateful" or inject
        kind = (
            "restart_injection"
            if inject and self.config.execution_mode == "restart"
            else ("stage" if stepped else "solve")
        )
        with self.segment(name, amount, kind):
            seed = self.seed(name)
            if stepped:
                step = MealpyStepAdapter(backend)
                step._initialize_bound(problem, self.ev, name, ceiling, seed, starts)
                if inject:
                    installed = step.inject_starts(rows, stage=stage)
                    self.metadata.setdefault("native_transfers", {}).setdefault(name, []).append(
                        dict(requested=len(rows), installed=installed)
                    )
                if stage is None or not stage.stopped:
                    step.run_steps(step.model.epoch)
                step.finalize()
                if self.config.execution_mode == "stateful":
                    self.metadata.setdefault("stateful_runs", {}).setdefault(name, []).append(
                        dict(epochs=step.epoch, interrupted=step.interrupted)
                    )
            else:
                backend.search(problem, seed, starts)
        if name in self.failed:
            return
        if isinstance(backend, MealpyAdapter) and backend.population_source == "observations":
            self.metadata.setdefault("interrupted_transfers", {}).setdefault(name, []).append(
                self.count(name)
            )
        pop = step.get_population() if stepped else backend.points(name, self.ev.context)
        if transform is not None:
            pop = [
                replace(p, solution=repair(self.problem, transform(p.solution), generated=True))
                for p in pop
            ]
        if not pop:
            fallback = stage.best if stage is not None else self.ev.source_best(name)
            if fallback is not None:
                pop = [fallback]
        self.observe(name, pop)
        history = step.model.history if stepped else backend.history
        if history is not None and self.config.save_history:
            self.metadata.setdefault("native_convergence", {}).setdefault(name, []).append(
                list(history.list_global_best_fit)
            )

    def result(self) -> EnsembleResult:
        if self.ev.best is None:
            raise RuntimeError("No valid objective observation before termination")
        b = self.ev.best
        credits = {}
        for k, c in self.ev.credits.items():
            n = self.count(k)
            credits[k] = dict(
                c,
                improvement_per_evaluation=c["improvement"] / max(1, n),
                allocation_percent=100 * n / self.budget.nfe,
            )
        reason = self.budget.reason
        if reason is None:
            if self.metadata.get("checkpoint", {}).get("status") == "paused":
                reason = "checkpoint"
            elif "early_stopping" in self.metadata:
                reason = "early_stopping"
            elif self.failed:
                reason = "optimizer_error"
            else:
                reason = "optimizers_finished"
        return EnsembleResult(
            b.solution.copy(),
            b.fitness,
            self.problem.minmax,
            self.budget.nfe,
            self.budget.elapsed,
            reason,
            self.ev.bests,
            credits,
            self.budget.counts,
            self.times,
            self.history,
            self.ev.archive.top(),
            self.config.seed,
            self.metadata,
        )


@dataclass(kw_only=True)
class BaseEnsemble(ABC):
    """Common estimator interface. Every solve constructs fresh run state.

    Parameters
    ----------
    max_evaluations : int
        Global cap on objective invocations across all stages.
    max_time : float, optional
        Wall-clock limit in seconds checked before each evaluation.
    seed : int, optional
        Root entropy for independent random streams.
    n_jobs : int
        Workers for independent searches, base levels or cooperative populations.
    verbose : bool
        Emit the final summary via the Python logger.
    save_history : bool
        Record objective, selection and coordination events.
    save_population : bool
        Retain population snapshots at recorded coordination boundaries.
    archive_size : int
        Maximum number of elite observations retained.
    archive_tolerance : float
        Absolute per-coordinate tolerance for duplicate detection.
    execution_mode : str
        Use the mode supported by the strategy and its adapters.
    native_transfer : str
        Use "inject" for re-evaluated transfers after a required native initialization.
    error_policy : str
        Propagate failures with "raise" or disable a failed search with "skip".
    """

    max_evaluations: int = 10000
    max_time: float | None = None
    seed: int | None = None
    n_jobs: int = 1
    verbose: bool = False
    save_history: bool = True
    save_population: bool = False
    archive_size: int = 50
    archive_tolerance: float = 1e-10
    execution_mode: str = "black_box"
    error_policy: str = "raise"
    native_transfer: str = "reject"
    modes: ClassVar[tuple] = ("black_box", "stateful")
    parallel: ClassVar[bool] = False
    result_: ClassVar[EnsembleResult | None] = None

    def validate_parameters(self) -> None:
        """Check common parameters and execution compatibility."""
        integer(self.max_evaluations, "max_evaluations")
        integer(self.n_jobs, "n_jobs")
        integer(self.archive_size, "archive_size")
        if self.max_time is not None and (not np.isfinite(self.max_time) or self.max_time <= 0):
            raise ValueError("max_time must be finite and positive")
        if not np.isfinite(self.archive_tolerance) or self.archive_tolerance < 0:
            raise ValueError("archive_tolerance must be finite and nonnegative")
        if self.seed is not None:
            integer(self.seed, "seed", 0)
        if self.error_policy not in ("raise", "skip"):
            raise ValueError("error_policy must be raise or skip")
        if self.execution_mode not in self.modes:
            raise ValueError(f"{type(self).__name__} supports execution_mode in {self.modes}")
        if self.native_transfer not in ("reject", "inject"):
            raise ValueError("native_transfer must be reject or inject")
        if self.native_transfer == "inject" and self.execution_mode == "black_box":
            raise ValueError("native_transfer='inject' requires stateful or restart execution")
        if self.n_jobs != 1 and not self.parallel:
            raise ValueError(f"{type(self).__name__} requires n_jobs=1 for ordered decisions")

    def get_params(self) -> dict:
        """Return constructor parameters without fitted state."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.init}

    def set_params(self, **params) -> "BaseEnsemble":
        """Validate updates before committing them and resetting results."""
        unknown = set(params) - self.get_params().keys()
        if unknown:
            raise ValueError(f"Unknown parameters {unknown}")
        replace(self, **params).validate_parameters()
        for key, value in params.items():
            setattr(self, key, value)
        self.reset()
        return self

    def reset(self) -> None:
        """Forget the previous result without altering optimizer specifications."""
        self.result_ = None

    def solve(
        self,
        problem: dict | mealpy.Problem,
        *,
        checkpoint_path: str | Path | None = None,
        objective_id: str | None = None,
        pause_after: int | None = None,
        checkpoint_interval: int | None = None,
    ) -> EnsembleResult:
        """Optimize one scalar objective from fresh independent streams.

        Parameters
        ----------
        problem : dict or mealpy.Problem
            An encoded search space, direction and scalar objective.
        checkpoint_path : path-like, optional
            New JSON journal for a deterministic serial or ordered island run.
        objective_id : str, optional
            Required with a journal. Identify the objective, data and callbacks.
        pause_after : int, optional
            Pause before the next call after this cumulative number of evaluations.
        checkpoint_interval : int, optional
            Write a recovery point every specified number of evaluations.

        Returns
        -------
        EnsembleResult
            The best completed observation, measured costs and diagnostics.

        Raises
        ------
        RuntimeError
            If the run terminates without any valid observation.
        """
        return self._execute(
            problem, checkpoint_path, objective_id, pause_after, checkpoint_interval, False
        )

    def resume(
        self,
        problem: dict | mealpy.Problem,
        checkpoint_path: str | Path,
        *,
        objective_id: str,
        pause_after: int | None = None,
        checkpoint_interval: int | None = None,
    ) -> EnsembleResult:
        """Reconstruct a paused run and continue with its original total budget.

        Supply the same problem, objective identifier and configuration as in
        solve. The checkpoint stores measurements, never executable objects.
        Restored calls contribute to cumulative counts but do not invoke the
        objective again. Runtime measures this invocation, including replay.
        """
        return self._execute(
            problem, checkpoint_path, objective_id, pause_after, checkpoint_interval, True
        )

    def _execute(
        self, problem, path, objective_id, pause_after, interval, resume: bool
    ) -> EnsembleResult:
        self.reset()
        self.validate_parameters()
        journal = None
        if path is not None:
            concurrent = self.n_jobs > 1 or getattr(self, "parallel_backend", "thread") == "process"
            journal_type = IslandCheckpointJournal if concurrent else CheckpointJournal
            journal = journal_type(self, path, objective_id, pause_after, interval, resume)
        elif resume or any(v is not None for v in (objective_id, pause_after, interval)):
            raise ValueError("Checkpoint options require checkpoint_path")
        run = Run(
            self, problem, resolve(self.optimizers), entropy=journal.entropy if journal else None
        )
        if isinstance(journal, IslandCheckpointJournal) and resume:
            # Concurrent sources can reach live work at different times.
            # Validate all prefixes in isolation before permitting any new call.
            start = run.budget.start
            journal.execute(run, verify=True)
            run = Run(self, problem, resolve(self.optimizers), entropy=journal.entropy)
            run.budget.start = start
        if journal is not None:
            journal.execute(run)
        else:
            self._optimize(run)
        self.result_ = run.result()
        if self.verbose:
            logger.info(self.result_.summary())
        return self.result_

    @abstractmethod
    def _optimize(self, run: Run) -> None:
        """Coordinate optimization within one run."""

    def get_best(self) -> EnsembleResult:
        """Return the last run including its incumbent."""
        if self.result_ is None:
            raise RuntimeError("Call solve first")
        return self.result_

    def get_history(self) -> EnsembleHistory:
        """Return the last event log."""
        return self.get_best().history

    def get_statistics(self) -> dict:
        """Return per-source contributions."""
        return self.get_best().optimizer_contributions

    def export_results(self, path) -> None:
        """Save the last run."""
        self.get_best().save(path)

    def plot_convergence(self, **kwargs):
        """Visualize the last run."""
        return self.get_best().plot_convergence(**kwargs)


@dataclass
class Portfolio(BaseEnsemble):
    """Ensemble taking a sequence or a name-to-optimizer mapping."""

    optimizers: Any
