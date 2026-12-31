"""Maximize a negative quadratic with a shifted peak."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import WeightedEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-2.0,) * 4, ub=(4.0,) * 4),
        obj_func=lambda x: -np.sum((x - 1) ** 2),
        minmax="max",
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    model = WeightedEnsemble(
        models, weighting="softmax", temperature=0.5, max_evaluations=budget, seed=42
    )
    result = model.solve(problem)
    print(result.summary(), result.solution)


if __name__ == "__main__":
    main()
