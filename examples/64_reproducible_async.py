"""Compare two concurrent asynchronous runs under deterministic publication."""

import os

import numpy as np
from mealpy import DE, GWO, PSO, FloatVar

from mhensemble import IslandEnsemble


def objective(x):
    return np.sum((x - 0.25) ** 2)


if __name__ == "__main__":
    problem = dict(
        bounds=FloatVar((-5.0,) * 5, (5.0,) * 5), minmax="min", obj_func=objective, log_to=None
    )
    model = IslandEnsemble(
        {
            "swarm": PSO.OriginalPSO(50, 10),
            "de": DE.OriginalDE(50, 32),
            "wolves": GWO.OriginalGWO(50, 16),
        },
        parallel_backend=os.getenv("MHE_BACKEND", "thread"),
        n_jobs=2,
        migration_mode="asynchronous",
        async_order="deterministic",
        migration_interval=1,
        migration_size=2,
        sharing="archive",
        replacement="worst",
        reevaluate=True,
        max_evaluations=900,
        seed=17,
    )
    original = model.solve(problem)
    repeat = model.solve(problem)
    assert repeat.nfe == original.nfe == 900
    np.testing.assert_array_equal(original.convergence, repeat.convergence)
    assert original.migration_history == repeat.migration_history
    assert original.optimizer_contributions == repeat.optimizer_contributions
    stats = original.metadata["asynchronous"]
    print("First ten publications", stats["schedule"][:10])
    print("Packets delivered", stats["delivered"], "best fitness", original.fitness)
