"""Inspect source and destination boundaries during asynchronous migration."""

import os

import numpy as np
from mealpy import DE, GWO, PSO, FloatVar

from mhensemble import CooperativeEnsemble


def shifted_sphere(x):
    return np.sum((x - 0.25) ** 2)


if __name__ == "__main__":
    problem = dict(
        bounds=FloatVar((-5.0,) * 5, (5.0,) * 5), minmax="min", obj_func=shifted_sphere, log_to=None
    )
    model = CooperativeEnsemble(
        [PSO.OriginalPSO(80, 10), DE.OriginalDE(80, 12), GWO.OriginalGWO(80, 16)],
        parallel_backend=os.getenv("MHE_BACKEND", "thread"),
        n_jobs=2,
        migration_mode="asynchronous",
        topology="ring",
        migration_interval=2,
        migration_size=2,
        replacement="worst",
        reevaluate=True,
        island_budgets=[240, 300, 360],
        max_evaluations=900,
        seed=17,
    )
    result = model.solve(problem)
    print(result.optimizer_evaluations, result.fitness)
    print(result.metadata["asynchronous"])
    for event in result.migration_history[:5]:
        print(
            event["source"],
            event["source_cycle"],
            "->",
            event["destination"],
            event["destination_cycle"],
            event["accepted"],
        )
