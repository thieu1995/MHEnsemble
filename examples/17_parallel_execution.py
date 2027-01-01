"""Independent threads with a deterministic thread-safe objective."""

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
    model = IndependentEnsemble(models, n_jobs=2, max_evaluations=budget, seed=42)
    result = model.solve(problem)
    print(result.summary(), result.metadata["workers"])


if __name__ == "__main__":
    main()
