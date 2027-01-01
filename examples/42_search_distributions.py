"""Compare a record shared across full, limited and single-parent strategies."""

import mealpy as m

from mhensemble import CooperativeEnsemble

if __name__ == "__main__":
    problem = dict(
        bounds=m.FloatVar(lb=(-5.0,) * 8, ub=(5.0,) * 8),
        obj_func=lambda x: x @ x,
        minmax="min",
        log_to=None,
    )
    portfolio = CooperativeEnsemble(
        [
            m.XNES.OriginalXNES(10, 12),
            m.LMCMA.OriginalLMCMA(10, 12),
            m.OPOA2015.OriginalOPOA2015(10),
        ],
        seed=18,
        max_evaluations=280,
        migration_interval=2,
        sharing="global_best",
        replacement="only_if_better",
    )
    result = portfolio.solve(problem)
    print(result.fitness, result.optimizer_evaluations, len(result.migration_history))
