"""Repeat a synchronous ring with identical island budgets on one and two workers."""

import numpy as np
from mealpy import DE, GWO, PSO, FloatVar

from mhensemble import IslandEnsemble

if __name__ == "__main__":
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4),
        minmax="min",
        obj_func=lambda x: x @ x,
        log_to=None,
    )
    model = IslandEnsemble(
        [PSO.OriginalPSO(30, 10), DE.OriginalDE(30, 12), GWO.OriginalGWO(30, 16)],
        migration_interval=2,
        migration_size=2,
        topology="ring",
        island_budgets=[130, 150, 180],
        max_evaluations=460,
        seed=48,
    )
    serial = model.solve(problem)
    threaded = model.set_params(n_jobs=2).solve(problem)
    np.testing.assert_array_equal(serial.solution, threaded.solution)
    assert serial.migration_history == threaded.migration_history
    print(threaded.optimizer_evaluations, len(threaded.migration_history), threaded.fitness)
