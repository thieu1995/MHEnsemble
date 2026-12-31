"""Inspect accepted exchanges in a heterogeneous swarm portfolio."""

from collections import Counter

import numpy as np
from mealpy import ACOR, ARO, JA, SSA, ZOA, FloatVar

from mhensemble import IslandEnsemble


def main():
    problem = dict(
        bounds=FloatVar((-6.0, -3.0, -7.0, -1.5), (2.0, 8.0, 3.0, 6.0)),
        obj_func=lambda x: np.sum((x - np.array([0.12, -0.34, 0.56, 1.23])) ** 2) - 7,
        minmax="min",
        log_to=None,
    )
    result = IslandEnsemble(
        [
            ACOR.OriginalACOR(20, 12),
            ARO.LARO(20, 12),
            JA.LevyJA(20, 12),
            SSA.DevSSA(20, 12),
            ZOA.OriginalZOA(20, 12),
        ],
        topology="bidirectional_ring",
        migration_interval=2,
        migration_size=2,
        seed=87,
        max_evaluations=1000,
    ).solve(problem)
    sources = Counter(e["origin"] for e in result.migration_history if e["accepted"])
    print(result.summary(), sources)


if __name__ == "__main__":
    main()
