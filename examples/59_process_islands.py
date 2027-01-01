"""Spawn persistent island workers and compare against an equal-quota serial run."""

import numpy as np
from mealpy import DE, GWO, PSO, FloatVar

from mhensemble import IslandEnsemble


def sphere(x):
    """A module-level objective is importable by spawned workers."""
    return x @ x


if __name__ == "__main__":
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4),
        minmax="min",
        obj_func=sphere,
        log_to=None,
    )
    model = IslandEnsemble(
        [PSO.OriginalPSO(30, 10), DE.OriginalDE(30, 12), GWO.OriginalGWO(30, 16)],
        migration_interval=1,
        migration_size=2,
        topology="ring",
        reevaluate=True,
        island_budgets=[130, 150, 180],
        max_evaluations=460,
        seed=48,
    )
    serial = model.solve(problem)
    result = model.set_params(n_jobs=2, parallel_backend="process").solve(problem)
    np.testing.assert_array_equal(serial.solution, result.solution)
    assert serial.migration_history == result.migration_history
    print(result.metadata["worker_pids"])
    print(result.optimizer_evaluations, len(result.migration_history), result.fitness)
