"""Cooperate across unequal native groups, teachers and a secondary population."""

import numpy as np
from mealpy import BSO, HGSO, SFO, TLO, FloatVar

from mhensemble import IslandEnsemble


def main():
    problem = dict(
        bounds=FloatVar((-5.0,) * 5, (5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum((x - 0.4) ** 2),
        log_to=None,
    )
    model = IslandEnsemble(
        [
            BSO.OriginalBSO(20, 13, m_clusters=2),
            HGSO.OriginalHGSO(20, 13, n_clusters=2),
            TLO.ImprovedTLO(20, 12, n_teachers=2),
            SFO.ImprovedSFO(20, 12, pp=0.5),
        ],
        topology="ring",
        migration_interval=1,
        migration_size=2,
        max_evaluations=640,
        seed=43,
    )
    result = model.solve(problem)
    print(result.summary(), result.optimizer_evaluations)


if __name__ == "__main__":
    main()
