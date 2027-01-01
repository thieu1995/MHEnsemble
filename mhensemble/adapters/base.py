"""Black-box extension boundary for optimizers and explicit factories."""

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import mealpy
import numpy as np
from mealpy.utils.constraints import FeasibilityMixin

from ..core.archive import Candidate
from ..core.budget import BudgetExhausted, integer
from ..core.evaluator import ObjectiveEvaluator
from ..core.problem import normalize, repair
from .registry import (
    DESIGN_SEARCHES,
    IN_PLACE_TRIALS,
    MULTITASK_BY_NAME,
    MULTITASK_CLASSES,
    NATIVE_STARTS_ONLY,
    NO_EVOLUTION,
    PARTICLE_SWARMS,
    STATEFUL_BY_NAME,
    STATEFUL_CLASSES,
)


class _TransferWindow:
    """Retain a bounded set of completed measurements for unsafe interruptions."""

    def __init__(self, problem: mealpy.Problem, size: int):
        self.objective = problem.obj_func
        self.sign = 1 if problem.minmax == "min" else -1
        self.recent = deque(maxlen=size)
        self.best = None

    def __call__(self, x: np.ndarray) -> float:
        value = self.objective(x)
        # The bound objective writes the repaired position back before returning.
        point = (np.array(x, copy=True), float(np.asarray(value).item()))
        self.recent.append(point)
        if self.best is None or self.sign * point[1] < self.sign * self.best[1]:
            self.best = point
        return value

    def points(self) -> list[tuple[np.ndarray, float]]:
        """Keep the best observation, then fill with the latest other trials."""
        if self.best is None:
            return []
        others = [point for point in reversed(self.recent) if point is not self.best]
        return [self.best, *others[: len(self.recent) - 1]]


class OptimizerAdapter(ABC):
    """Implement search using only the supplied objective for all evaluations.

    The adapter is copied for every run. Optionally retain evaluated
    (position, fitness) pairs in population for subsequent transfers.
    """

    pop_size: int
    population: list[tuple[np.ndarray, float]]
    parallel_safe = False
    supports_starts = True

    def __init__(self, pop_size: int):
        self.pop_size = integer(pop_size, "pop_size")
        self.population = []
        self.history = None

    @abstractmethod
    def search(
        self, problem: mealpy.Problem, seed: int, starting_solutions: np.ndarray | None
    ) -> None:
        """Run a fresh search via problem.obj_func and respect evaluation stops."""

    def points(self, name: str, context: object) -> list[Candidate]:
        """Extract evaluated candidates for transfer."""
        return [Candidate(x, float(y), name, context=context) for x, y in self.population]

    def configuration(self) -> dict:
        """Return non-executable configuration data."""
        return {"optimizer": type(self).__name__, "pop_size": self.pop_size}


class MealpyAdapter(OptimizerAdapter):
    """Execute a fresh optimizer via MEALPY solve in single mode."""

    parallel_safe = True

    def __init__(self, optimizer: mealpy.Optimizer):
        if not isinstance(optimizer, mealpy.Optimizer):
            raise TypeError("Expected a MEALPY optimizer")
        size = (
            optimizer.fixed_pop_size if type(optimizer) is mealpy.DE.SAP_DE else optimizer.pop_size
        )
        if type(optimizer) in DESIGN_SEARCHES:
            # A previously solved instance can still hold the last design size.
            size = optimizer.get_parameters().get("pop_size")
        if size is None and type(optimizer) in DESIGN_SEARCHES:
            self.pop_size = None
            self.population = []
            self.history = None
        else:
            super().__init__(size)
        if type(optimizer) is mealpy.SHADE.DevSHADE and optimizer.pop_size < 10:
            raise ValueError("DevSHADE samples p from [2 / pop_size, 0.2] and needs pop_size >= 10")
        if (
            type(optimizer) is mealpy.CA.OriginalCA
            and optimizer.accepted_rate * optimizer.pop_size < 1
        ):
            raise ValueError("OriginalCA needs accepted_rate * pop_size >= 1 to update beliefs")
        if type(optimizer) is mealpy.ORCA.OriginalOrcaOA and (
            optimizer.n_removes < 1 or optimizer.R0 < 0
        ):
            raise ValueError("OriginalOrcaOA needs p_percent * pop_size >= 1 and R0 >= 0")
        if type(optimizer) is mealpy.SquirrelSA.OriginalSquirrelSA and not (
            2 <= optimizer.n_food_sources <= optimizer.pop_size - 3
        ):
            raise ValueError("OriginalSquirrelSA needs 2 <= n_food_sources <= pop_size - 3")
        self.supports_starts = type(optimizer) not in (
            *NATIVE_STARTS_ONLY,
            *MULTITASK_CLASSES,
            *NO_EVOLUTION,
        )
        self.prototype = optimizer
        self.model = None
        self.best = None
        self.population_source = "native"

    def configure_problem(self, problem: mealpy.Problem) -> None:
        """Validate single-task execution and resolve size without objective calls."""
        if type(self.prototype) in NO_EVOLUTION:
            raise ValueError(NO_EVOLUTION[type(self.prototype)])
        if type(self.prototype) in MULTITASK_CLASSES:
            raise ValueError("Use MealpyMultitaskStepAdapter with at least two separate problems")
        if isinstance(self.prototype, FeasibilityMixin) and any(
            getattr(problem, key, None) is not None
            for key in ("constraints", "equality_constraints")
        ):
            raise ValueError(
                "The ensemble ranks scalar fitness only. Encode constraints using repair or an objective penalty."
            )
        if type(self.prototype) is mealpy.NelderMead.OriginalNelderMead:
            self.pop_size = problem.n_dims + 1
        elif (
            type(self.prototype) in DESIGN_SEARCHES
            and self.prototype.get_parameters()["pop_size"] is None
        ):
            model = self.fresh()
            model.problem = problem
            self.pop_size = integer(model._default_size(), "pop_size")

    def fresh(self) -> mealpy.Optimizer:
        """Reconstruct from constructor inputs without copying past histories."""
        # This 3.2.0 reconstruction method preserves optional kwargs and positional inputs.
        return self.prototype._new_with_parameters({})

    def configuration(self) -> dict:
        params = {**self.prototype._init_kwargs, **self.prototype.get_parameters()}
        if type(self.prototype) is mealpy.PO.OriginalPO:
            # MEALPY records the expanded square, but its constructor accepts n.
            params["pop_size"] = self.prototype.pop_n
        return dict(optimizer=type(self.prototype).__name__, params=params)

    def prepare_starts(self, problem: mealpy.Problem, starting_solutions, seed: int | None):
        """Repair PSO positions before MEALPY copies them into personal memory.

        The position and velocity streams are independent in MEALPY 3.2.0.
        Sampling starts on a local problem leaves the optimizer stream intact.
        """
        if starting_solutions is not None and not self.supports_starts:
            raise ValueError(
                f"{type(self.prototype).__name__} requires native initialization and ignores starting_solutions"
            )
        if type(self.prototype) not in PARTICLE_SWARMS:
            return starting_solutions
        if starting_solutions is None:
            if not callable(getattr(problem, "repair", None)):
                return None
            sampler = normalize(problem)
            sampler.set_seed(seed)
            starting_solutions = [sampler.generate_solution() for _ in range(self.pop_size)]
        return np.array([repair(problem, x) for x in starting_solutions])

    def search(self, problem: mealpy.Problem, seed: int, starting_solutions=None) -> None:
        """Run the native solver. An interrupted epoch cannot be resumed."""
        self.best = None
        self.population = []
        self.population_source = "native"
        self.configure_problem(problem)
        m = self.model = self.fresh()
        starting_solutions = self.prepare_starts(problem, starting_solutions, seed)
        window = None
        # Unknown classes carry no guarantee about the order of those writes.
        if type(m) in IN_PLACE_TRIALS or type(m) not in STATEFUL_CLASSES:
            window = _TransferWindow(problem, self.pop_size)
            problem = normalize(problem)
            problem.obj_func = window
        try:
            self.best = m.solve(
                problem, mode="single", seed=seed, starting_solutions=starting_solutions
            )
        except BudgetExhausted:
            if window is not None:
                self.population_source = "observations"
                self.population = window.points()
            raise
        finally:
            self.history = m.history
            if self.population_source == "native":
                self.population = [
                    (a.solution.copy(), float(a.target.fitness))
                    for a in ([] if m.pop is None else m.pop)
                    if a is not None and a.target is not None
                ]

    def solve(
        self, problem, *, max_evaluations: int, seed: int = 0, starting_solutions=None
    ) -> Candidate:
        """Run a standalone budgeted search and return its best actual observation."""
        from ..core.budget import EvaluationBudget

        ev = ObjectiveEvaluator(problem, EvaluationBudget(max_evaluations))
        name = type(self.prototype).__name__
        try:
            self.search(ev.bind(name), seed, starting_solutions)
        except BudgetExhausted:
            if not ev.best:
                raise
        self.nfe = ev.budget.nfe
        return ev.best


def make_adapter(spec: Any) -> OptimizerAdapter:
    """Resolve qualified names locally and bare names via MEALPY's public registry."""
    if isinstance(spec, Mapping):
        key = spec["optimizer"]
        if isinstance(key, str):
            cls = (
                (STATEFUL_BY_NAME.get(key) or MULTITASK_BY_NAME.get(key))
                if "." in key
                else mealpy.get_all_optimizers(verbose=False).get(key)
            )
            if cls is None:
                raise ValueError(f"Unknown MEALPY optimizer {key!r}")
            spec = cls(**spec.get("params", {}))
        else:
            spec = key
    if callable(spec) and not isinstance(spec, (mealpy.Optimizer, OptimizerAdapter)):
        spec = spec()
    if isinstance(spec, MealpyAdapter):
        adapter = MealpyAdapter(spec.prototype)
        adapter.pop_size = spec.pop_size
        return adapter
    if isinstance(spec, OptimizerAdapter):
        return deepcopy(spec)
    if isinstance(spec, mealpy.Optimizer):
        if isinstance(spec, mealpy.DE.JADE) and int(spec.pop_size * spec.pt) < 1:
            raise ValueError("JADE needs pop_size * pt >= 1")
        return MealpyAdapter(spec)
    raise TypeError("Expected a MEALPY optimizer, factory, specification or OptimizerAdapter")


def resolve(specs) -> dict[str, OptimizerAdapter]:
    """Assign stable unique identifiers, preserving explicit names."""
    if not isinstance(specs, (Mapping, Sequence)) or isinstance(specs, str) or not specs:
        raise ValueError("Provide a nonempty sequence or mapping of optimizers")
    out = {}
    for name, spec in specs.items() if isinstance(specs, Mapping) else ((None, s) for s in specs):
        if name is None and isinstance(spec, Mapping):
            name = spec.get("name")
        adapter = make_adapter(spec)
        if name is None:
            base = adapter.configuration()["optimizer"]
            name = base
            i = 1
            while name in out:
                i += 1
                name = f"{base}_{i}"
        if not isinstance(name, str) or not name or name.startswith("@") or name in out:
            raise ValueError(f"Duplicate or invalid optimizer identifier {name!r}")
        out[name] = adapter
    return out
