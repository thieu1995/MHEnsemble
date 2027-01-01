"""Combine a cooling chain with orbital, opposition and wind searches."""

import numpy as np
from mealpy import KOA, SA, TWO, WDO, FloatVar

from mhensemble import CooperativeEnsemble


def main():
    problem = dict(
        bounds=FloatVar((-4.0,) * 6, (4.0,) * 6),
        obj_func=lambda x: np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2),
        minmax="min",
        log_to=None,
    )
    result = CooperativeEnsemble(
        [
            KOA.OriginalKOA(30, 12),
            TWO.OppoTWO(30, 13),
            WDO.OriginalWDO(30, 12),
            SA.GaussianSA(epoch=30, pop_size=2),
        ],
        migration_interval=3,
        migration_size=1,
        topology="ring",
        seed=53,
        max_evaluations=750,
    ).solve(problem)
    print(result.summary(), result.optimizer_evaluations)


if __name__ == "__main__":
    main()
