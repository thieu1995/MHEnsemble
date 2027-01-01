"""Cooperate across a ring on a five-dimensional Sphere."""

import os

import numpy as np
from mealpy import DE, GWO, PSO, WOA, FloatVar

from mhensemble import CooperativeEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    model = CooperativeEnsemble(
        [*models, GWO.OriginalGWO(500, 12), WOA.OriginalWOA(500, 12)],
        topology="ring",
        migration_interval=2,
        migration_size=2,
        max_evaluations=budget,
        seed=42,
    )
    result = model.solve(problem)
    print(result.summary())
    print(result.solution)
    print(result.optimizer_contributions)


if __name__ == "__main__":
    main()
