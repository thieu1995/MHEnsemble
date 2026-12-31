"""Cooperate across opposition-based wolves and feedback-driven whales."""

import numpy as np
from mealpy import GWO, WOA, FloatVar

from mhensemble import CooperativeEnsemble


def main():
    problem = dict(
        bounds=FloatVar((-6.0,) * 6, (6.0,) * 6),
        obj_func=lambda x: np.sum(x * x + 10 * (1 - np.cos(2 * np.pi * x))),
        minmax="min",
        log_to=None,
    )
    model = CooperativeEnsemble(
        [
            GWO.OGWO(30, 12),
            GWO.ChaoticGWO(30, 12),
            WOA.HI_WOA(30, 12, feedback_max=3),
            WOA.OriginalWOAmM(30, 12),
        ],
        seed=5,
        topology="ring",
        migration_interval=2,
        migration_size=3,
        max_evaluations=910,
    )
    result = model.solve(problem)
    print(result.summary(), result.optimizer_evaluations)
    print("Accepted transfers", sum(e["accepted"] for e in result.migration_history))


if __name__ == "__main__":
    main()
