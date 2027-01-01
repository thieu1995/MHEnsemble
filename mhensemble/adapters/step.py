"""Version-specific control of the unmodified MEALPY 3.2.0 lifecycle."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import mealpy as m
import numpy as np
from mealpy.utils.constraints import FeasibilityMixin
from mealpy.utils.continuous import ContinuousSearch

from ..core.archive import Candidate
from ..core.budget import BudgetExhausted, EvaluationBudget, integer
from ..core.evaluator import ObjectiveEvaluator, StageProgress
from ..core.problem import normalize
from .base import MealpyAdapter, make_adapter
from .discrete import receive_discrete, validate_encoding
from .migration import install_migrant, sort_recipients
from .registry import (
    BOUNDED_EPOCHS,
    DISCRETE_SEARCHES,
    DYNAMIC_STATE,
    EPOCH_STATE,
    MULTITASK_CLASSES,
    NO_EVOLUTION,
    STATEFUL_CLASSES,
)


@dataclass(frozen=True)
class Capabilities:
    """Declared backend features. Parallel means independent outer threads."""

    black_box: bool = True
    stateful: bool = False
    extraction: bool = True
    injection: bool = False
    restart_transfer: bool = True
    state_preserving_migration: bool = False
    parallel: bool = True
    multitask_stateful: bool = False
    post_initialization_transfer: bool = False
    unsupported_reason: str | None = None


def capabilities(optimizer) -> Capabilities:
    """Inspect an optimizer without running it."""
    adapter = make_adapter(optimizer)
    if isinstance(adapter, MealpyAdapter) and type(adapter.prototype) in NO_EVOLUTION:
        return Capabilities(
            black_box=False,
            extraction=False,
            restart_transfer=False,
            parallel=False,
            unsupported_reason=NO_EVOLUTION[type(adapter.prototype)],
        )
    if isinstance(adapter, MealpyAdapter) and type(adapter.prototype) in MULTITASK_CLASSES:
        return Capabilities(
            black_box=False, restart_transfer=False, parallel=False, multitask_stateful=True
        )
    step = isinstance(adapter, MealpyAdapter) and type(adapter.prototype) in STATEFUL_CLASSES
    return Capabilities(
        stateful=step,
        injection=step,
        post_initialization_transfer=step and not adapter.supports_starts,
        state_preserving_migration=step,
        restart_transfer=adapter.supports_starts,
        parallel=adapter.parallel_safe,
    )


class _EpochTrace:
    """Replay the measured prefix of one native initialization or evolve call."""

    def __init__(self, objective, budget: EvaluationBudget):
        self.objective = objective
        self.budget = budget
        self.clear()

    def clear(self) -> None:
        self.active = False
        self.rows = []
        self.blocked = None
        self.index = 0

    def begin(self, opt: m.Optimizer) -> None:
        if self.blocked is None:
            self.native_nfe = opt.nfe_counter
        else:
            opt.nfe_counter = self.native_nfe
        self.index = 0
        self.active = True

    def __call__(self, x):
        if not self.active:
            return self.objective(x)
        if self.index < len(self.rows):
            proposed, measured, fitness = self.rows[self.index]
            if not np.array_equal(x, proposed):
                raise RuntimeError("Epoch replay diverged from the measured prefix")
            if isinstance(x, np.ndarray) and x.flags.writeable:
                x[:] = measured
            self.index += 1
            return fitness
        if self.blocked is not None and not np.array_equal(x, self.blocked):
            raise RuntimeError("Epoch replay diverged at the interrupted proposal")
        proposed = np.array(x, copy=True)
        try:
            if self.budget.reason:
                raise BudgetExhausted(self.budget.reason)
            value = self.objective(x)
        except BudgetExhausted:
            self.blocked = proposed
            raise
        self.blocked = None
        self.rows.append((proposed, np.array(x, copy=True), value))
        self.index += 1
        return value


@dataclass
class _Initialization:
    """Keep caller-provided starts and the prepared positions across interruptions."""

    seed: int | None
    starts: object
    prepared: bool = False


class _EpochCheckpoint:
    """Snapshot mutable state without copying an entire optimization history."""

    _tails = ("list_current_best", "list_global_best", "list_current_worst", "list_global_worst")

    def __init__(self, opt: m.Optimizer, *, full: bool = False):
        keys = ("pop", "g_best", "g_worst", "generator", "rng", *EPOCH_STATE.get(type(opt), ()))
        self.original_keys = set(vars(opt))
        if full or type(opt) in DYNAMIC_STATE:
            # Include nested models, changing populations and their shared arrays.
            # Never follow the bound objective back to the evaluation ledger.
            keys = self.original_keys.difference(
                {
                    "history",
                    "problem",
                    "logger",
                    "validator",
                    "termination",
                    "parameters",
                    "params_name_ordered",
                    "_init_args",
                    "_init_kwargs",
                }
            )
        # Some fields first appear inside evolve(). Others alias live agents.
        self.missing = [key for key in keys if not hasattr(opt, key)]
        state = {k: getattr(opt, k) for k in keys if k not in self.missing}
        # Intermediate updates with save=False can replace the latest record.
        self.lengths = {k: len(getattr(opt.history, k)) for k in self._tails}
        tails = {k: getattr(opt.history, k)[-1] for k, n in self.lengths.items() if n}
        self.problem = opt.problem
        self.dimensions = (opt.problem._n_objs, deepcopy(opt.problem.obj_weights))
        self.state, self.tails = deepcopy((state, tails))
        self.variables = [deepcopy(v.generator.bit_generator.state) for v in opt.problem.bounds]

    def restore(self, opt: m.Optimizer) -> None:
        """Roll back the native generation while retaining measured evaluations."""
        for key in set(vars(opt)) - self.original_keys:
            if hasattr(opt, key):
                delattr(opt, key)
        for key, value in self.state.items():
            setattr(opt, key, value)
        for key, length in self.lengths.items():
            entries = getattr(opt.history, key)
            del entries[length:]
            if length:
                entries[-1] = self.tails[key]
        opt.problem = self.problem
        opt.problem._n_objs, opt.problem.obj_weights = self.dimensions
        for var, state in zip(opt.problem.bounds, self.variables, strict=True):
            var.generator.bit_generator.state = state


class MealpyStepAdapter:
    """Hold one initialized optimizer until termination or reset.

    The adapter exposes the last complete population on interruption. Standalone
    searches can resume initialization or a partial epoch before finalization.
    The evaluator keeps every observation, including partial-epoch improvements.
    """

    def __init__(self, optimizer):
        self.adapter = make_adapter(optimizer)
        support = capabilities(self.adapter)
        if support.unsupported_reason:
            raise ValueError(support.unsupported_reason)
        if support.multitask_stateful:
            raise ValueError("Use MealpyMultitaskStepAdapter for multiple problems")
        if not support.stateful:
            raise ValueError(
                "Unregistered stateful optimizer. Choose execution_mode='restart' "
                "explicitly or use a registered MEALPY class"
            )
        prototype = self.adapter.prototype
        if type(prototype) is m.TLO.ImprovedTLO and prototype.pop_size % prototype.n_teachers:
            raise ValueError(
                "ImprovedTLO requires pop_size divisible by n_teachers for complete teams"
            )
        self.reset()

    def reset(self) -> None:
        """Release all run-specific state."""
        self.model = None
        self.evaluator = None
        self.epoch = 0
        self.finished = False
        self._finalized = False
        self.interrupted = False
        self._origin = {}
        self._next_origin = 0
        self._defer_sort = False
        self._trace = None
        self._initialization: _Initialization | None = None

    def initialization_cost_for(self, problem) -> int:
        """Resolve dimension-dependent design sizes without calling the objective."""
        self.adapter.configure_problem(normalize(problem))
        return self.initialization_cost

    @property
    def initialization_cost(self) -> int:
        """Nominal calls to create a fresh population including opposition trials."""
        cls = type(self.adapter.prototype)
        size = self.adapter.pop_size
        if size is None:
            raise ValueError("Use initialization_cost_for(problem) for dimension-dependent designs")
        if cls in (m.GWO.OGWO, m.TWO.EnhancedTWO, m.SLO.ModifiedSLO, m.SLO.ImprovedSLO):
            return 2 * size
        if cls in (m.DO.OriginalDO, m.SARO.DevSARO, m.SARO.OriginalSARO, m.HCO.OriginalHCO):
            return 2 * size
        if cls is m.TPO.DevTPO:
            return size * (int(np.sqrt(size)) + 1)
        if cls is m.CLCO.OriginalCLCO:
            return size + 1
        if cls in (m.SFO.OriginalSFO, m.SFO.ImprovedSFO):
            return size + self.adapter.prototype.s_size
        if cls is m.TWO.OppoTWO:
            return size + size // 2
        return size

    @contextmanager
    def migration_batch(self):
        """Keep slot indices stable until all incoming edges have been processed."""
        if self._defer_sort or self.is_terminated():
            raise RuntimeError("A migration batch needs a live optimizer outside another batch")
        self._sort_pending = False
        self._defer_sort = True
        try:
            yield
        finally:
            self._defer_sort = False
            if self._sort_pending:
                sort_recipients(self.model)

    def initialize(
        self,
        problem=None,
        *,
        seed: int | None = None,
        starting_solutions=None,
        max_evaluations: int | None = None,
        evaluator: ObjectiveEvaluator | None = None,
        name: str | None = None,
        ceiling: int | None = None,
        save_population: bool = False,
    ):
        """Initialize a new population with an optional shared objective ledger."""
        self.reset()
        standalone = evaluator is None and ceiling is None
        if evaluator is None:
            limit = max_evaluations if max_evaluations is not None else 2**63 - 1
            evaluator = ObjectiveEvaluator(problem, EvaluationBudget(limit))
        name = name or type(self.adapter.prototype).__name__
        backend = evaluator.bind(name, lambda: self.ceiling, save_population=save_population)
        if standalone and max_evaluations is not None:
            self._trace = _EpochTrace(backend.obj_func, evaluator.budget)
            backend.obj_func = self._trace
        return self._initialize_bound(backend, evaluator, name, ceiling, seed, starting_solutions)

    def _initialize_bound(self, backend, evaluator, name, ceiling, seed, starting_solutions):
        """Start from a run-bound problem, including mapped stacking objectives."""
        self.evaluator = evaluator
        opt = self.model = self.adapter.fresh()
        self.name = name
        self.ceiling = ceiling
        self.adapter.configure_problem(backend)
        opt.check_problem(backend, seed)
        opt.check_mode_and_workers("single", None)
        opt.check_termination("start", None, None)
        starts = deepcopy(starting_solutions) if self._trace is not None else starting_solutions
        self._initialize_population(_Initialization(seed, starts))
        return self

    def _initialize_population(self, state: _Initialization) -> bool:
        """Advance only the initialization phase, preserving its original RNG streams."""
        opt = self.model
        trace = self._trace
        if trace is not None:
            # On interruption we expose an empty population to the caller.
            # Native initialization expects None when it has no starts.
            opt.pop = None
            checkpoint = _EpochCheckpoint(opt, full=True)
            trace.begin(opt)
        try:
            opt.initialize_variables()
            if not state.prepared:
                state.starts = self.adapter.prepare_starts(opt.problem, state.starts, state.seed)
                state.prepared = True
            opt.before_initialization(deepcopy(state.starts) if trace is not None else state.starts)
            opt.initialization()
            opt.after_initialization()
            opt.before_main_loop()
            if trace is not None and trace.blocked is not None:
                raise RuntimeError("Initialization replay ended before the interrupted proposal")
        except BudgetExhausted:
            if trace is not None:
                checkpoint.restore(opt)
                self._initialization = state
            self.interrupted = True
            opt.nfe_counter = self.get_nfe()
            opt.pop = []
            return False
        except Exception:
            self.finished = True
            raise
        finally:
            if trace is not None:
                trace.active = False
        if trace is not None:
            trace.clear()
        self._initialization = None
        return True

    def is_terminated(self) -> bool:
        """Check epoch, time and evaluation limits."""
        return (
            self.model is None
            or self.finished
            or self.interrupted
            or self.epoch >= self.model.epoch
            or bool(self.evaluator.budget.reason)
            or (self.ceiling is not None and self.get_nfe() >= self.ceiling)
        )

    @property
    def can_resume(self) -> bool:
        """Whether the standalone adapter can continue under a higher evaluation limit."""
        return bool(
            self._trace is not None
            and self.model is not None
            and not self.finished
            and self.epoch < self.model.epoch
            and not self._defer_sort
            and self.evaluator.budget.reason == "max_evaluations"
            and (not self.interrupted or self._trace.blocked is not None)
        )

    def resume(self, *, max_evaluations: int) -> bool:
        """Extend the cumulative budget and finish initialization or one epoch.

        Resume an interrupted initialization or evolve call. At an exact
        boundary, start the next epoch. Return True if that phase completed,
        or False if the longer measured prefix still ends mid-phase. Call
        before finalize().
        """
        if not self.can_resume:
            raise RuntimeError("Resume requires an exhausted standalone search before finalization")
        self.evaluator.budget.extend(max_evaluations)
        self.interrupted = False
        if self._initialization is not None:
            return self._initialize_population(self._initialization)
        return self.step()

    def step(self) -> bool:
        """Complete at most one native epoch. Return whether it completed."""
        if self._defer_sort:
            raise RuntimeError("Complete the migration batch before evolving")
        if self.is_terminated():
            return False
        opt = self.model
        budget = self.evaluator.budget
        available = min(
            budget.remaining,
            self.ceiling - self.get_nfe() if self.ceiling is not None else budget.remaining,
        )
        checkpoint = None
        if (
            type(opt) not in BOUNDED_EPOCHS
            or available < 3 * opt.pop_size
            or budget.max_time is not None
            or (self._trace is not None and self._trace.blocked is not None)
        ):
            checkpoint = _EpochCheckpoint(opt, full=self._trace is not None)
        trace = self._trace if checkpoint is not None else None
        if trace is not None:
            trace.begin(opt)
        start = perf_counter()
        try:
            opt.evolve(self.epoch + 1)
            if trace is not None and trace.blocked is not None:
                raise RuntimeError("Epoch replay ended before the interrupted proposal")
        except BudgetExhausted:
            if checkpoint is not None:
                checkpoint.restore(opt)
            opt.nfe_counter = self.get_nfe()
            self.interrupted = True
            return False
        except Exception:
            if checkpoint is not None:
                checkpoint.restore(opt)
            self.finished = True
            raise
        finally:
            if trace is not None:
                trace.active = False
        if trace is not None:
            trace.clear()
        self.epoch += 1
        ordered, opt.g_best = opt.update_global_best_agent(opt.pop)
        if opt.sort_flag:
            opt.pop = ordered
        opt.track_optimize_step(opt.pop, self.epoch, perf_counter() - start)
        self.finished = bool(opt.check_termination("end", None, self.epoch))
        if self._origin:
            retained = {getattr(a, "mhensemble_origin", None) for a in [*opt.pop, opt.g_best]}
            self._origin = {k: v for k, v in self._origin.items() if k in retained}
        return True

    def run_steps(self, n: int) -> int:
        """Run up to n epochs without reinitializing the optimizer."""
        before = self.epoch
        for _ in range(integer(n, "n", 0)):
            if not self.step():
                break
        return self.epoch - before

    def get_nfe(self) -> int:
        """Number of actual objective calls from this optimizer."""
        return 0 if self.model is None else self.evaluator.budget.counts[self.name]

    def get_best(self) -> Candidate | None:
        """Return the best native incumbent, including partial-epoch observations."""
        if self.model is None:
            return None
        observed = self.evaluator.bests.get(self.name)
        a = self.model.g_best
        if a is None:
            return observed
        if (
            self.interrupted
            and observed
            and self.evaluator.sign * observed.fitness < self.evaluator.sign * a.target.fitness
        ):
            return observed
        return self._point(a)

    def _point(self, a) -> Candidate:
        known = self._origin.get(getattr(a, "mhensemble_origin", None))
        if (
            known is not None
            and known.fitness == a.target.fitness
            and np.array_equal(known.solution, a.solution)
        ):
            return known
        return Candidate(
            a.solution, float(a.target.fitness), self.name, context=self.evaluator.context
        )

    def get_member(self, index: int) -> Candidate:
        """Read a single population slot without copying all other members."""
        if self.model is None:
            raise RuntimeError("Initialize the adapter before reading a member")
        return self._point(self.model.pop[index])

    def get_population(self) -> list[Candidate]:
        """Return an isolated snapshot of the last complete generation."""
        if self.model is None:
            return []
        return [self._point(a) for a in self.model.pop]

    def inject_solutions(self, solutions, indices=None, *, reevaluate: bool = False) -> int:
        """Install evaluated migrants or evaluate new positions before installation.

        Raw vectors always incur objective calls. A Candidate can reuse its
        fitness only if it belongs to this evaluator's context.
        """
        return self._inject(solutions, indices, reevaluate=reevaluate)

    def inject_starts(self, points, *, stage: StageProgress | None = None) -> int:
        """Measure transferred rows after native initialization and replace the worst slots."""
        if self.epoch or self.model is None:
            raise RuntimeError("Transfer starts immediately after initialization")
        if self.is_terminated():
            return 0
        rows = [p.solution if isinstance(p, Candidate) and not p.provenance else p for p in points]
        return self._inject(rows, None, reevaluate=True, stage=stage)

    def _inject(self, solutions, indices, *, reevaluate: bool, stage=None) -> int:
        if self.is_terminated():
            raise RuntimeError("Injection requires a live stateful optimizer")
        opt = self.model
        ev = self.evaluator
        if indices is None:
            indices = np.argsort([-ev.sign * a.target.fitness for a in opt.pop])[: len(solutions)]
        if (
            len(indices) != len(solutions)
            or len(set(indices)) != len(indices)
            or any(i < 0 or i >= len(opt.pop) for i in indices)
        ):
            raise ValueError("Use distinct valid population indices for each migrant")
        installed = 0
        for i, p in zip(indices, solutions, strict=True):
            if type(opt) in DISCRETE_SEARCHES:
                validate_encoding(opt, p.solution if isinstance(p, Candidate) else p)
            if not isinstance(p, Candidate) or reevaluate or not p.evaluated_for(ev.context):
                x = p.solution if isinstance(p, Candidate) else p
                path = p.provenance + (p.source,) if isinstance(p, Candidate) else ()
                try:
                    ev.evaluate(
                        self.name, x, self.ceiling, generated=True, provenance=path, stage=stage
                    )
                except BudgetExhausted:
                    break
                p = ev.last[self.name]
                opt.nfe_counter += 1
                if type(opt) in DISCRETE_SEARCHES:
                    validate_encoding(opt, p.solution)
            agent = install_migrant(opt, i, p)
            if type(opt) in DISCRETE_SEARCHES:
                receive_discrete(opt, agent)
            # Native Agent.copy() preserves custom data but assigns a new ID.
            # Two individuals can have identical positions and different origins.
            self._next_origin += 1
            agent.update(mhensemble_origin=self._next_origin)
            self._origin[self._next_origin] = replace(p, provenance=p.provenance + (self.name,))
            if isinstance(opt, (ContinuousSearch, FeasibilityMixin)):
                # Native intermediate probes compete with the population in _record.
                opt._finalize_agent(agent)
                if type(opt) is m.EsCMAgES.OriginalEsCMAgES and opt._cost(agent) < opt._cost(
                    opt._local_best
                ):
                    opt.mean = agent.solution.copy()
                    opt._local_best = agent.copy()
                    opt._previous_cost = opt._cost(agent)
                    opt.age = 0
                    opt._restart_pending = False
            installed += 1
        if installed:
            ordered, opt.g_best = opt.update_global_best_agent(opt.pop, save=False)
            opt.g_worst = opt.history.list_global_worst[-1].copy()
            if opt.sort_flag or type(opt) is m.AEMNA.OriginalAEMNA:
                if self._defer_sort:
                    self._sort_pending = True
                else:
                    sort_recipients(opt, ordered)
        return installed

    def finalize(self) -> Candidate | None:
        """Finalize native history once, including runs with no completed epochs."""
        if self.model is None:
            return None
        if self.epoch and not getattr(self, "_finalized", False):
            self.model.track_optimize_process()
        self._finalized = True
        self._initialization = None
        if self._trace is not None:
            self._trace.clear()
        self.finished = True
        return self.get_best()
