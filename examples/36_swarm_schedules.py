"""Compare evaluation costs for different native update schedules."""

import numpy as np
from mealpy import EPC, NWOA, ORCA, BeesA, FloatVar

from mhensemble import IslandEnsemble


def main():
    problem = dict(
        bounds=FloatVar((-6.0,) * 4, (6.0,) * 4),
        obj_func=lambda x: np.sum(np.floor(x + 0.5) ** 2),
        minmax="min",
        log_to=None,
    )
    result = IslandEnsemble(
        [
            BeesA.ProbBeesA(16, 12),
            EPC.DevEPC(16, 12),
            NWOA.OriginalNWOA(16, 12),
            ORCA.OriginalOrcaOA(16, 12),
        ],
        migration_interval=2,
        seed=77,
        max_evaluations=960,
    ).solve(problem)
    print(result.summary(), result.optimizer_evaluations)
    for name in result.optimizer_evaluations:
        counts = [
            event["used"]
            for event in result.allocation_history
            if event["kind"] == "step" and event["source"] == name
        ]
        print(name, counts)


if __name__ == "__main__":
    main()
