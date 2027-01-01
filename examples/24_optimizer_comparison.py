"""Compare under equal objective caps."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import CooperativeEnsemble, IndependentEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    for method in [
        IndependentEnsemble([models[0]]),
        IndependentEnsemble(models),
        CooperativeEnsemble(models, migration_interval=2),
    ]:
        result = method.set_params(max_evaluations=budget, seed=23).solve(problem)
        print(type(method).__name__, list(result.optimizer_results), result.summary())


if __name__ == "__main__":
    main()
