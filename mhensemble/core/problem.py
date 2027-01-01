"""Normalize a problem without probing the objective or reseeding user variables."""

from copy import copy, deepcopy

import numpy as np
from mealpy import FloatVar, PermutationVar, Problem


def normalize(problem: dict | Problem) -> Problem:
    """Accept MEALPY's two problem formats and isolate each backend's generators."""
    if isinstance(problem, dict):
        if not callable(problem.get("obj_func")) or "bounds" not in problem:
            raise ValueError("Provide bounds and a callable obj_func")
        p = Problem(**{**problem, "log_to": None})
    elif isinstance(problem, Problem):
        p = copy(problem)
        p.set_bounds(problem.bounds)
    else:
        raise TypeError("Expected a MEALPY Problem or problem dictionary")
    if p.minmax not in ("min", "max") or p.n_dims < 1:
        raise ValueError("Expected min or max and at least one variable")
    if type(p).get_target is not Problem.get_target or "get_target" in vars(p):
        raise ValueError("Custom get_target bypasses accounting. Implement obj_func instead")
    if p.obj_weights is not None and not np.array_equal(np.ravel(p.obj_weights), [1]):
        raise ValueError("Only a single unweighted objective is supported")
    if not np.isfinite([p.lb, p.ub]).all() or np.any(p.lb > p.ub):
        raise ValueError("Finite ordered bounds required")
    p.obj_weights = deepcopy(p.obj_weights)
    p.log_to = None
    return p


def continuous(problem: Problem) -> bool:
    """Only plain FloatVar coordinates support arithmetic combinations by default."""
    return all(type(bound) is FloatVar for bound in problem.bounds)


def repair(problem: Problem, x, *, generated: bool = False) -> np.ndarray:
    """Apply encoded-space correction, optional repair and validation to a copy."""
    x = np.array(x, dtype=float, copy=True)
    if x.shape != (problem.n_dims,) or not np.isfinite(x).all():
        raise ValueError("Invalid solution dimension or nonfinite coordinate")
    if generated or (continuous(problem) and (np.any(x < problem.lb) or np.any(x > problem.ub))):
        x = problem.correct_solution(x)
    if (fn := getattr(problem, "repair", None)) is not None:
        x = np.asarray(fn(x), dtype=float)
    if x.shape != (problem.n_dims,) or not np.isfinite(x).all():
        raise ValueError("Repair must return a finite vector of the original dimension")
    if continuous(problem) and (np.any(x < problem.lb) or np.any(x > problem.ub)):
        raise ValueError("Repair returned a point outside the bounds")
    if (check := getattr(problem, "validate", None)) is not None and not check(x):
        raise ValueError("Solution rejected by problem validation")
    if len(problem.bounds) == 1 and type(problem.bounds[0]) is PermutationVar:
        # ACO passes encoded routes directly to array-indexing objectives.
        if np.array_equal(np.sort(x), np.arange(problem.n_dims)):
            return x.astype(int)
    return x
