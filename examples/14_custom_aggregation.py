"""Clip an extrapolated candidate and evaluate it."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import WeightedEnsemble


def extrapolate(x, w):
    return x[0] + 0.25 * (x[0] - w @ x)


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    model = WeightedEnsemble(
        models, aggregation=extrapolate, weighting="rank", max_evaluations=budget, seed=42
    )
    result = model.solve(problem)
    print(result.summary(), result.history.aggregations)


if __name__ == "__main__":
    main()
