"""Exchange evaluated observations between fitted models and a genetic search."""

import mealpy as m

from mhensemble import IslandEnsemble

if __name__ == "__main__":
    problem = dict(
        bounds=m.FloatVar(lb=(-5.0,) * 4, ub=(5.0,) * 4),
        obj_func=lambda x: -(x @ x),
        minmax="max",
        log_to=None,
    )
    models = [
        m.AEMNA.OriginalAEMNA(8, 12),
        m.LaMCTS.OriginalLaMCTS(8, 12),
        m.ASGA.OriginalASGA(8, 12),
        m.DCEM.OriginalDCEM(8, 12),
    ]
    result = IslandEnsemble(models, seed=13, max_evaluations=350, migration_interval=2).solve(
        problem
    )
    print(result.fitness, result.optimizer_evaluations, len(result.migration_history))
