"""Chain two searches and revisit the first configuration."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import SequentialEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    model = SequentialEnsemble(
        models,
        transfer="perturbed",
        order=[0, 1, 0],
        top_k=4,
        perturbation=0.02,
        max_evaluations=budget,
        seed=42,
    )
    result = model.solve(problem)
    print(result.summary(), result.allocation_history)


if __name__ == "__main__":
    main()
