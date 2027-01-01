"""Compare held-out learned and online selection with separate training costs."""

import os

import numpy as np
from mealpy import DE, GWO, PSO, FloatVar
from sklearn.ensemble import RandomForestRegressor

from mhensemble import BanditEnsemble, LearnedEnsemble


def problem(fn):
    return dict(bounds=FloatVar((-5.0,) * 5, (5.0,) * 5), minmax="min", obj_func=fn, log_to=None)


if __name__ == "__main__":
    budget = int(os.environ.get("MHE_BUDGET", "240"))
    models = [PSO.OriginalPSO(500, 12), DE.OriginalDE(500, 12), GWO.OriginalGWO(500, 12)]
    learned = LearnedEnsemble(
        models,
        estimator=RandomForestRegressor(
            n_estimators=32, min_samples_leaf=2, random_state=11, n_jobs=1
        ),
        warmup_budget=24,
        selection_interval=24,
        max_evaluations=budget,
    )
    bandit = BanditEnsemble(models, selection_interval=24, max_evaluations=budget)
    train = [
        lambda x: np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10),
        lambda x: np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2),
    ]
    data = [
        learned.set_params(seed=seed).collect_training_data(problem(fn))
        for seed in [113, 227]
        for fn in train
    ]
    learned.fit(np.vstack([x for x, _, _ in data]), np.concatenate([y for _, y, _ in data]))
    print("Training calls", sum(n for _, _, n in data))
    for seed in [42, 73]:
        for model in [learned, bandit]:
            result = model.set_params(seed=seed).solve(problem(lambda x: x @ x))
            print(type(model).__name__, seed, result.nfe, result.fitness)
