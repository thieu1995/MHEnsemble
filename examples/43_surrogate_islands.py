"""Use native design sizes and a grouped surrogate under one call limit."""

import mealpy as m

from mhensemble import IslandEnsemble
from mhensemble.adapters import MealpyStepAdapter

if __name__ == "__main__":
    problem = dict(
        bounds=m.FloatVar(lb=(-5.0,) * 4, ub=(5.0,) * 4),
        obj_func=lambda x: x @ x,
        minmax="min",
        log_to=None,
    )
    models = [
        m.NelderMead.OriginalNelderMead(6),
        m.SACCEAMII.OriginalSACCEAMII(6, group_size=2, inner_epoch=3),
        m.EfficientGO.OriginalEfficientGO(6, inner_evals=48),
    ]
    print(
        "Initial design sizes",
        [MealpyStepAdapter(o).initialization_cost_for(problem) for o in models],
    )
    result = IslandEnsemble(models, seed=28, max_evaluations=130, migration_interval=1).solve(
        problem
    )
    print(result.fitness, result.optimizer_evaluations, len(result.migration_history))
