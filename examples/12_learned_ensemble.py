"""Train a regressor only on separate benchmark trajectories."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar
from sklearn.ensemble import RandomForestRegressor

from mhensemble import LearnedEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "480"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    selector = LearnedEnsemble(
        models,
        estimator=RandomForestRegressor(
            n_estimators=32, min_samples_leaf=2, random_state=8, n_jobs=1
        ),
        selection_interval=30,
        warmup_budget=30,
        max_evaluations=budget,
        seed=202,
    )
    # Each target uses the next observed interval for that arm under round-robin collection.
    train = [
        lambda x: x @ x,
        lambda x: np.sum((x - 1.0) ** 2),
        lambda x: np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2),
        lambda x: np.sum(x * x - 10 * np.cos(2 * np.pi * x) + 10),
    ]
    rows = []
    for seed, objective in enumerate(train):
        selector.set_params(seed=seed)
        rows.append(selector.collect_training_data(dict(problem, obj_func=objective)))
    selector.fit(np.vstack([x for x, _, _ in rows]), np.concatenate([y for _, y, _ in rows]))
    print("Training evaluations", sum(cost for _, _, cost in rows))
    for seed, shift in [(101, -1.5), (102, 2.25)]:
        unseen = dict(problem, obj_func=lambda x, shift=shift: np.sum((x - shift) ** 2))
        result = selector.set_params(seed=seed).solve(unseen)
        print("Deployment", shift, result.summary())


if __name__ == "__main__":
    main()
