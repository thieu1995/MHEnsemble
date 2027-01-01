"""Exchange points between gradient-based search, pattern search and annealing."""

import mealpy as m

from mhensemble import IslandEnsemble

if __name__ == "__main__":
    problem = dict(
        bounds=m.FloatVar(lb=(-4.0,) * 4, ub=(4.0,) * 4),
        obj_func=lambda x: (x - 1.0) @ (x - 1.0),
        minmax="min",
        log_to=None,
    )
    models = [
        m.BFGS.OriginalBFGS(epoch=9),
        m.CoranaSA.OriginalCoranaSA(epoch=9),
        m.GeneralizedPS.OriginalGeneralizedPS(epoch=9),
    ]
    result = IslandEnsemble(
        models, seed=25, max_evaluations=175, migration_interval=2, replacement="only_if_better"
    ).solve(problem)
    print(result.fitness, result.optimizer_evaluations, len(result.migration_history))
