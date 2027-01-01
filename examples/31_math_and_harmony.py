"""Migrate into a varying neighborhood alongside a harmony memory."""

import numpy as np
from mealpy import CEM, GMO, HC, HS, FloatVar

from mhensemble import IslandEnsemble


def main():
    problem = dict(
        bounds=FloatVar((-5.0,) * 5, (5.0,) * 5),
        obj_func=lambda x: np.sum(np.abs(x - np.arange(5))),
        minmax="min",
        log_to=None,
    )
    model = IslandEnsemble(
        [
            HC.OriginalHC(18, 12, neighbour_size=7),
            CEM.OriginalCEM(18, 12, n_best=4),
            GMO.OriginalGMO(18, 12),
            HS.DevHS(18, 12),
        ],
        migration_interval=2,
        migration_size=2,
        seed=42,
        max_evaluations=600,
    )
    result = model.solve(problem)
    print(result.summary(), result.optimizer_evaluations)


if __name__ == "__main__":
    main()
