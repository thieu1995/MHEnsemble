"""A separate execution boundary for MEALPY's multifactorial optimizers."""

from collections.abc import Sequence
from time import perf_counter

import mealpy as m
import numpy as np

from ..core.archive import Candidate
from ..core.budget import BudgetExhausted, EvaluationBudget, integer
from ..core.evaluator import ObjectiveEvaluator
from .base import MealpyAdapter, make_adapter
from .registry import MULTITASK_CLASSES
from .step import _EpochCheckpoint


class MealpyMultitaskStepAdapter:
    """Advance one native MFEA or MFEAII instance over multiple tasks.

    Each task has an independent objective, direction and ledger. A single
    evaluation limit spans all tasks. The result is ordered by input task.
    This adapter is intentionally separate from single-objective portfolios.
    """

    def __init__(self, optimizer):
        self.adapter = make_adapter(optimizer)
        if (
            not isinstance(self.adapter, MealpyAdapter)
            or type(self.adapter.prototype) not in MULTITASK_CLASSES
        ):
            raise ValueError("Expected OriginalMFEA or OriginalMFEAII")
        self.reset()

    def reset(self) -> None:
        """Discard populations, task histories and the shared ledger."""
        self.model = None
        self.budget = None
        self.evaluators = []
        self.epoch = 0
        self.interrupted = self.finished = False

    def initialization_cost_for(self, problems: Sequence) -> int:
        """Return the size of the full initial set of task populations."""
        if not isinstance(problems, (list, tuple)) or len(problems) < 2:
            raise ValueError("MFEA needs at least two problems")
        return self.adapter.pop_size * len(problems)

    def initialize(
        self,
        problems: Sequence[dict | m.Problem],
        *,
        seed: int | None = None,
        starting_solutions=None,
        max_evaluations: int = 2**63 - 1,
        max_time: float | None = None,
    ):
        """Initialize all tasks. Starts are unit chromosomes in MEALPY task order."""
        self.reset()
        self.initialization_cost_for(problems)
        self.budget = EvaluationBudget(max_evaluations, max_time)
        self.evaluators = [ObjectiveEvaluator(p, self.budget, save_history=False) for p in problems]
        opt = self.model = self.adapter.fresh()
        opt.tasks = [ev.bind(f"task_{i}") for i, ev in enumerate(self.evaluators)]
        for task in opt.tasks[1:]:
            task.set_seed(seed)
        opt.check_problem(opt.tasks[0], seed)
        opt.check_mode_and_workers("single", None)
        opt.check_termination("start", None, None)
        try:
            opt.initialize_variables()
            opt.before_initialization(
                None if starting_solutions is None else np.array(starting_solutions, copy=True)
            )
            opt.initialization()
            opt.after_initialization()
            opt.before_main_loop()
        except BudgetExhausted:
            self.interrupted = True
            opt.nfe_counter = self.budget.nfe
            opt.pop = []
            opt.subpopulations = [[] for _ in problems]
        return self

    def is_terminated(self) -> bool:
        """Check the shared budget, task group lifetime and native epoch limit."""
        return (
            self.model is None
            or self.finished
            or self.interrupted
            or self.epoch >= self.model.epoch
            or bool(self.budget.reason)
        )

    def step(self) -> bool:
        """Advance a full mating round, rolling back partial populations on exhaustion."""
        if self.is_terminated():
            return False
        opt = self.model
        # MFEA draws one child for each selected parent, including odd pools.
        count = len(opt.tasks) * (opt.pop_size // 2)
        checkpoint = (
            _EpochCheckpoint(opt)
            if self.budget.remaining < count or self.budget.max_time is not None
            else None
        )
        start = perf_counter()
        try:
            opt.evolve(self.epoch + 1)
        except BudgetExhausted:
            if checkpoint is not None:
                checkpoint.restore(opt)
            opt.nfe_counter = self.budget.nfe
            self.interrupted = True
            return False
        self.epoch += 1
        _, opt.g_best = opt.update_global_best_agent(opt.pop)
        opt.track_optimize_step(opt.pop, self.epoch, perf_counter() - start)
        self.finished = bool(opt.check_termination("end", None, self.epoch))
        return True

    def run_steps(self, n: int) -> int:
        """Run up to n complete native mating rounds."""
        start = self.epoch
        for _ in range(integer(n, "n", 0)):
            if not self.step():
                break
        return self.epoch - start

    def _task(self, task: int) -> int:
        index = integer(task, "task", 0)
        if index >= len(self.evaluators):
            raise ValueError("Expected an index of an initialized task")
        return index

    def get_nfe(self, task: int | None = None) -> int:
        """Count actual calls across all tasks or a zero-based task index."""
        if task is None:
            return self.budget.nfe if self.budget else 0
        return self.budget.counts[f"task_{self._task(task)}"]

    def get_best(self, task: int) -> Candidate | None:
        """Return this task's best actual observation, including partial rounds."""
        return self.evaluators[self._task(task)].best

    def get_population(self, task: int) -> list[Candidate]:
        """Return isolated measured points in task coordinates."""
        idx = self._task(task)
        return [
            Candidate(
                a.solution, a.target.fitness, f"task_{idx}", context=self.evaluators[idx].context
            )
            for a in self.model.subpopulations[idx]
        ]

    def get_chromosomes(self, task: int) -> np.ndarray:
        """Copy the task's unit chromosomes in the unified search space."""
        idx = self._task(task)
        width = max(t.n_dims for t in self.model.tasks)
        return np.array([a.chromosome for a in self.model.subpopulations[idx]]).reshape(-1, width)

    def inject_chromosomes(self, task: int, chromosomes) -> int:
        """Evaluate every proposed row on the destination and retain its best P.

        Returns the number of newly evaluated agents retained. An objective
        value from a different task is never reused.
        """
        idx = self._task(task)
        if self.is_terminated():
            raise RuntimeError("Chromosome transfer needs a live optimizer")
        opt = self.model
        rows = np.array(chromosomes, dtype=float, copy=True)
        if (
            rows.ndim != 2
            or rows.shape[1] != max(t.n_dims for t in opt.tasks)
            or not np.all((rows >= 0) & (rows <= 1))
        ):
            raise ValueError("Expected unit chromosomes with one column per unified dimension")
        arrived = []
        for row in rows:
            try:
                arrived.append(opt._evaluate(row, idx))
            except BudgetExhausted:
                self.interrupted = True
                opt.nfe_counter = self.budget.nfe
                break
        ranked = opt.get_sorted_and_trimmed_population(
            opt.subpopulations[idx] + arrived, opt.pop_size, opt.tasks[idx].minmax
        )
        opt.subpopulations[idx] = ranked
        if idx == 0:
            opt.pop = ranked
            _, opt.g_best = opt.update_global_best_agent(opt.pop, save=False)
            opt.g_worst = opt.history.list_global_worst[-1].copy()
        retained = {id(a) for a in ranked}
        return sum(id(a) in retained for a in arrived)

    def finalize(self) -> tuple[Candidate | None, ...]:
        """Return per-task incumbents. An unobserved task has no candidate."""
        if self.model is None:
            raise RuntimeError("Initialize the adapter before finalization")
        if self.epoch and not self.finished:
            self.model.track_optimize_process()
        self.finished = True
        return tuple(ev.best for ev in self.evaluators)
