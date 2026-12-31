"""Allocate by smoothed observed success."""

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import AdaptiveEnsemble


def policy(observations, previous):
    return [0.1 + row["success_rate"] for row in observations]


if __name__ == "__main__":
    problem = dict(bounds=FloatVar((-3.0,) * 3, (3.0,) * 3), obj_func=np.linalg.norm)
    model = AdaptiveEnsemble(
        [DE.OriginalDE(50, 10), PSO.OriginalPSO(50, 10)],
        allocation=policy,
        max_evaluations=250,
        seed=5,
    )
    print(model.solve(problem).summary())
