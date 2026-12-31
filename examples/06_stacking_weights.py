"""Optimize simplex weights with differential evolution."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import StackingEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    model = StackingEnsemble(
        models,
        final_optimizer=DE.OriginalDE(500, 12),
        stacking_strategy="weights",
        max_evaluations=budget,
        seed=42,
    )
    result = model.solve(problem)
    print(result.summary(), result.solution)


if __name__ == "__main__":
    main()
