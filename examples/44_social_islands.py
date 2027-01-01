"""Mix an election grid, clustered experts and a heap of peers."""

import mealpy as m

from mhensemble import IslandEnsemble

if __name__ == "__main__":
    problem = dict(
        bounds=m.FloatVar(lb=(-5.0,) * 4, ub=(5.0,) * 4),
        obj_func=lambda x: x @ x,
        minmax="min",
        log_to=None,
    )
    models = [
        m.PO.OriginalPO(6, pop_size=4),
        m.ILA.OriginalILA(6, 12),
        m.HBO.OriginalHBO(6, 12),
        m.ChameleonSA.IChameleonSA(6, 12),
    ]
    result = IslandEnsemble(models, seed=27, max_evaluations=450, migration_interval=2).solve(
        problem
    )
    print(result.fitness, result.optimizer_evaluations, len(result.migration_history))
