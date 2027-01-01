"""Refine elite starts in the original decision space."""

import os

import numpy as np
from mealpy import DE, GWO, PSO, FloatVar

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
        final_optimizer=GWO.OriginalGWO(500, 12),
        stacking_strategy="elite_population",
        top_k=5,
        base_budget_ratio=0.65,
        max_evaluations=budget,
        seed=42,
    )
    result = model.solve(problem)
    print(result.summary())


if __name__ == "__main__":
    main()
