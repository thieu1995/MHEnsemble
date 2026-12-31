"""Exchange solutions between a shrinking population and evolution strategies."""

import numpy as np
from mealpy import EP, ES, SHADE, FloatVar

from mhensemble import IslandEnsemble


def main():
    problem = dict(
        bounds=FloatVar((-5.0,) * 5, (5.0,) * 5),
        obj_func=lambda x: np.sum((x - 0.7) ** 2),
        minmax="min",
        log_to=None,
    )
    islands = IslandEnsemble(
        [SHADE.OriginalL_SHADE(epoch=15, pop_size=24), ES.CMA_ES(15, 14), EP.LevyEP(15, 12)],
        migration_interval=2,
        migration_size=2,
        topology="ring",
        seed=202,
        max_evaluations=750,
    )
    result = islands.solve(problem)
    print(result.summary(), result.optimizer_evaluations)
    print("Accepted transfers", sum(e["accepted"] for e in result.migration_history))


if __name__ == "__main__":
    main()
