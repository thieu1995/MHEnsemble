"""Version-specific control of the unmodified MEALPY 3.2.0 lifecycle."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import mealpy as m
import numpy as np
from mealpy.utils.target import Target

from ..core.archive import Candidate
from ..core.budget import BudgetExhausted, EvaluationBudget, integer
from ..core.evaluator import ObjectiveEvaluator
from .base import MealpyAdapter, make_adapter
from .registry import BOUNDED_EPOCHS, EPOCH_STATE, PARTICLE_SWARMS, STATEFUL_CLASSES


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


def capabilities(optimizer) -> Capabilities:
    """Inspect an optimizer without running it."""
    adapter = make_adapter(optimizer)
    step = isinstance(adapter, MealpyAdapter) and type(adapter.prototype) in STATEFUL_CLASSES
    return Capabilities(
        stateful=step,
        injection=step,
        state_preserving_migration=step,
        restart_transfer=adapter.supports_starts,
        parallel=adapter.parallel_safe,
    )


class MealpyStepAdapter:
    """Hold one initialized optimizer until termination or reset.

    A budget interrupt ends the adapter. It exposes the last complete population
    and the evaluator retains any better observation from the unfinished epoch.
    """

    def __init__(self, optimizer):
        self.adapter = make_adapter(optimizer)
        if not capabilities(self.adapter).stateful:
            raise ValueError(
                "Unregistered stateful optimizer. Choose execution_mode='restart' "
                "explicitly or use a registered MEALPY class"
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
        self._defer_sort = False

    @property
    def initialization_cost(self) -> int:
        """Nominal calls to create a fresh population including opposition trials."""
        factor = 2 if type(self.adapter.prototype) is m.GWO.OGWO else 1
        return factor * self.adapter.pop_size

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
                self.model.pop, _ = self.model.get_sorted_population(
                    self.model.pop, self.model.problem.minmax
                )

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
        if evaluator is None:
            limit = max_evaluations if max_evaluations is not None else 2**63 - 1
            evaluator = ObjectiveEvaluator(problem, EvaluationBudget(limit))
        self.evaluator = evaluator
        opt = self.model = self.adapter.fresh()
        self.name = name or type(opt).__name__
        self.ceiling = ceiling
        backend = evaluator.bind(self.name, ceiling, save_population=save_population)
        opt.check_problem(backend, seed)
        opt.check_mode_and_workers("single", None)
        opt.check_termination("start", None, None)
        opt.initialize_variables()
        try:
            opt.before_initialization(
                self.adapter.prepare_starts(backend, starting_solutions, seed)
            )
            opt.initialization()
            opt.after_initialization()
            opt.before_main_loop()
        except BudgetExhausted:
            self.interrupted = True
            opt.nfe_counter = self.get_nfe()
            opt.pop = []
        return self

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
        ):
            keys = ("pop", "g_best", "g_worst", "generator", "rng", *EPOCH_STATE.get(type(opt), ()))
            # Some native fields are first assigned inside evolve().
            missing = [key for key in keys if not hasattr(opt, key)]
            checkpoint = deepcopy({k: getattr(opt, k) for k in keys if k not in missing})
            variable_states = [
                deepcopy(v.generator.bit_generator.state) for v in opt.problem.bounds
            ]
        start = perf_counter()
        try:
            opt.evolve(self.epoch + 1)
        except BudgetExhausted:
            if checkpoint is not None:
                for key in missing:
                    if hasattr(opt, key):
                        delattr(opt, key)
                for key, value in checkpoint.items():
                    setattr(opt, key, value)
                for var, state in zip(opt.problem.bounds, variable_states, strict=True):
                    var.generator.bit_generator.state = state
            opt.nfe_counter = self.get_nfe()
            self.interrupted = True
            return False
        self.epoch += 1
        ordered, opt.g_best = opt.update_global_best_agent(opt.pop)
        if opt.sort_flag:
            opt.pop = ordered
        opt.track_optimize_step(opt.pop, self.epoch, perf_counter() - start)
        self.finished = bool(opt.check_termination("end", None, self.epoch))
        if self._origin:
            retained = {self._key(a) for a in [*opt.pop, opt.g_best]}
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

    @staticmethod
    def _key(a) -> tuple:
        # MEALPY may copy an agent with a new ID during selection.
        return np.asarray(a.solution, dtype=float).tobytes(), float(a.target.fitness)

    def _point(self, a) -> Candidate:
        known = self._origin.get(self._key(a)) if self._origin else None
        if known is not None:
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
            if not isinstance(p, Candidate) or reevaluate or not p.evaluated_for(ev.context):
                x = p.solution if isinstance(p, Candidate) else p
                path = p.provenance + (p.source,) if isinstance(p, Candidate) else ()
                try:
                    ev.evaluate(self.name, x, self.ceiling, generated=True, provenance=path)
                except BudgetExhausted:
                    break
                p = ev.last[self.name]
                opt.nfe_counter += 1
            agent = opt.generate_empty_agent(p.solution.copy())
            agent.target = Target(p.fitness)
            if type(opt) in PARTICLE_SWARMS:
                agent.local_solution = agent.solution.copy()
                agent.local_target = agent.target.copy()
                if type(opt) is m.PSO.CL_PSO:
                    opt.flags[i] = 0
                elif type(opt) is m.PSO.P_PSO:
                    opt.dyn_delta_list[i] = opt.generator.uniform(0, 2 * np.pi)
                elif type(opt) is m.PSO.C_PSO:
                    # Enclose a possible new guide before the next bound contraction.
                    opt.dyn_lb = np.minimum(opt.dyn_lb, agent.solution)
                    opt.dyn_ub = np.maximum(opt.dyn_ub, agent.solution)
            if type(opt) is m.ES.CMA_ES:
                # The next native trial uses the stored step, not the position.
                agent.step = np.divide(
                    agent.solution - opt.x_mean,
                    opt.sigma,
                    out=np.zeros_like(opt.x_mean),
                    where=opt.sigma != 0,
                )
            if type(opt) is m.ABC.OriginalABC:
                opt.trials[i] = 0
            opt.pop[i] = agent
            if type(opt) is m.AAA.OriginalAAA:
                opt.starvation[i] = 0
                fitness = np.array([a.target.fitness for a in opt.pop])
                initial = opt.calculate_greatness(
                    np.ones(len(opt.pop)), fitness, opt.problem.minmax
                )
                opt.alg_size_matrix[i] = initial[i]
            if type(opt) is m.GWO.OriginalGWO:
                # Native GWO maintains a historical three-leader pool.
                _, opt.leaders, _ = opt.get_special_agents(
                    [*opt.leaders, agent], n_best=3, minmax=opt.problem.minmax
                )
            self._origin[self._key(agent)] = replace(p, provenance=p.provenance + (self.name,))
            installed += 1
        if installed:
            ordered, opt.g_best = opt.update_global_best_agent(opt.pop, save=False)
            opt.g_worst = opt.history.list_global_worst[-1].copy()
            if opt.sort_flag:
                if self._defer_sort:
                    self._sort_pending = True
                else:
                    opt.pop = ordered
        return installed

    def finalize(self) -> Candidate | None:
        """Finalize native history once, including runs with no completed epochs."""
        if self.model is None:
            return None
        if self.epoch and not getattr(self, "_finalized", False):
            self.model.track_optimize_process()
        self._finalized = True
        self.finished = True
        return self.get_best()
