"""Allocate calls to explicitly named independent searches."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import IndependentEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    model = IndependentEnsemble(
        {"explorer": models[0], "refiner": models[1]},
        allocation="weighted",
        budget_ratios=[2, 1],
        max_evaluations=budget,
        seed=42,
    )
    result = model.solve(problem)
    print(result.summary(), result.optimizer_evaluations)


if __name__ == "__main__":
    main()
