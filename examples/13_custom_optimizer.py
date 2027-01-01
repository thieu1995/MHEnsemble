"""Combine a user optimizer with MEALPY."""

import os

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import IndependentEnsemble
from mhensemble.adapters import OptimizerAdapter


class UniformSearch(OptimizerAdapter):
    """Independent sampling with optional starts and a bounded final population."""

    def search(self, problem, seed, starting_solutions):
        problem.set_seed(seed)
        starts = [] if starting_solutions is None else list(starting_solutions)
        for i in range(1000):
            x = starts[i] if i < len(starts) else problem.generate_solution()
            self.population.append((x, problem.obj_func(x)))
            self.population = self.population[-self.pop_size :]


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    model = IndependentEnsemble([UniformSearch(12), models[0]], max_evaluations=budget, seed=42)
    result = model.solve(problem)
    print(result.summary(), result.optimizer_evaluations)


if __name__ == "__main__":
    main()
