"""Evaluate ENOPPY gear ratio designs with integer decoding."""

import os

import numpy as np
from enoppy.paper_based.design_2020 import GearRatioProblem
from mealpy import DE, PSO, FloatVar

from mhensemble import SequentialEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    gear = GearRatioProblem()
    problem = dict(
        bounds=FloatVar(lb=gear.lb, ub=gear.ub),
        obj_func=lambda x: gear.evaluate(np.rint(x)),
        minmax="min",
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    model = SequentialEnsemble(models, transfer="top_k", max_evaluations=budget, seed=42)
    result = model.solve(problem)
    print(result.summary(), np.rint(result.solution).astype(int))


if __name__ == "__main__":
    main()
