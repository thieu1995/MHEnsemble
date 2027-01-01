"""Exchange community representatives and solutions from teaching and learning."""

import numpy as np
from mealpy import DRA, GSKA, TLO, FloatVar, WarSO

from mhensemble import IslandEnsemble


def main():
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4),
        obj_func=lambda x: -np.sum((x + 0.75) ** 2),
        minmax="max",
        log_to=None,
    )
    model = IslandEnsemble(
        [
            DRA.OriginalDRA(20, 12, n_groups=3),
            TLO.OriginalTLO(20, 12),
            WarSO.OriginalWarSO(20, 12),
            GSKA.OriginalGSKA(20, 12, kg=2),
        ],
        topology="star",
        migration_interval=2,
        migration_size=2,
        max_evaluations=640,
        seed=15,
    )
    result = model.solve(problem)
    print(result.summary(), result.optimizer_evaluations)


if __name__ == "__main__":
    main()
