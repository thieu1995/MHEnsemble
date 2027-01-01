"""Exchange archive elites between restarted searches."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar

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
        models,
        execution_mode="restart",
        migration_interval=2,
        sharing="archive",
        selection="diverse",
        replacement="worst",
        max_evaluations=budget,
        seed=42,
    )
    result = model.solve(problem)
    print(result.summary(), len(result.migration_history))


if __name__ == "__main__":
    main()
