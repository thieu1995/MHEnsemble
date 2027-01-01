"""Record paired runs and compute per-problem summaries."""

import csv
import os
from pathlib import Path

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import BanditEnsemble, IndependentEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    out = Path("example-output")
    out.mkdir(exist_ok=True)
    with (out / "experiment.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["shift", "method", "seed", "fitness", "nfe", "seconds"])
        for shift in [-2.0, 0.0, 1.5]:
            for method in [IndependentEnsemble(models), BanditEnsemble(models)]:
                name = type(method).__name__
                scores = []
                for seed in [7, 17, 27]:

                    def objective(x, shift=shift):
                        return np.sum((x - shift) ** 2)

                    result = method.set_params(seed=seed, max_evaluations=budget).solve(
                        dict(problem, obj_func=objective)
                    )
                    scores.append(result.fitness)
                    writer.writerow([shift, name, seed, result.fitness, result.nfe, result.runtime])
                    result.save(out / f"{shift}_{name}_{seed}.json")
                print(name, shift, "median", np.median(scores))


if __name__ == "__main__":
    main()
