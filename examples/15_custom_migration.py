"""Select migrants and apply a user-defined acceptance rule."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import IslandEnsemble


def extremes(ranked, k, rng):
    return [ranked[0], ranked[-1]][:k]


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    model = IslandEnsemble(
        models,
        migration_interval=1,
        selection=extremes,
        replacement="worst",
        acceptance=lambda migrant, resident: migrant.fitness < resident.fitness,
        migration_size=2,
        max_evaluations=budget,
        seed=42,
    )
    result = model.solve(problem)
    print(result.summary(), sum(e["accepted"] for e in result.migration_history))


if __name__ == "__main__":
    main()
