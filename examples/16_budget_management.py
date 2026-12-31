"""Count the calls made during a partial generation."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import StackingEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "103"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    counter = []

    def counted(x):
        counter.append(float(x @ x))
        return counter[-1]

    problem["obj_func"] = counted
    r = StackingEnsemble(
        models,
        models[1],
        stacking_strategy="archive",
        reserve=budget // 3,
        seed=42,
        max_evaluations=budget,
    ).solve(problem)
    assert r.nfe == len(counter) <= budget and r.fitness == min(counter)
    print(r.summary(), r.optimizer_evaluations)


if __name__ == "__main__":
    main()
