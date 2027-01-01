"""Compare native evaluation costs in a single cooperative run."""

import numpy as np
from mealpy import AAA, AEO, IWO, SMA, FloatVar

from mhensemble import CooperativeEnsemble


def main():
    problem = dict(
        bounds=FloatVar((-4.0,) * 6, (4.0,) * 6),
        obj_func=lambda x: np.sum(np.arange(1, 7) * (x - 0.3) ** 2),
        minmax="min",
        log_to=None,
    )
    model = CooperativeEnsemble(
        [
            AAA.OriginalAAA(12, 12),
            AEO.EnhancedAEO(12, 12),
            IWO.OriginalIWO(12, 12, seed_max=5),
            SMA.DevSMA(12, 12),
        ],
        topology="ring",
        migration_interval=1,
        max_evaluations=860,
        seed=45,
    )
    result = model.solve(problem)
    print(result.summary())
    print(result.optimizer_evaluations)


if __name__ == "__main__":
    main()
