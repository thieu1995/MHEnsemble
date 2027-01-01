"""Exchange particles across velocity, phase, comprehensive and quantum PSO."""

import numpy as np
from mealpy import PSO, FloatVar

from mhensemble import IslandEnsemble


def main():
    optimizers = [
        cls(epoch=15, pop_size=12)
        for cls in (
            PSO.AIW_PSO,
            PSO.LDW_PSO,
            PSO.P_PSO,
            PSO.HPSO_TVAC,
            PSO.C_PSO,
            PSO.CL_PSO,
            PSO.QDPSO,
        )
    ]
    problem = dict(
        bounds=FloatVar((-4.0,) * 5, (4.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum((x - 0.75) ** 2),
        log_to=None,
    )
    result = IslandEnsemble(
        optimizers,
        topology="ring",
        migration_interval=2,
        migration_size=2,
        seed=172,
        max_evaluations=840,
    ).solve(problem)
    print(result.summary())
    print("Accepted particles", sum(e["accepted"] for e in result.migration_history))


if __name__ == "__main__":
    main()
