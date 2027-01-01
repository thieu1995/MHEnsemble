"""Exchange vectors between component swarms and two-level block CMA."""

import mealpy as m

from mhensemble import IslandEnsemble

if __name__ == "__main__":
    problem = dict(
        bounds=m.FloatVar(lb=(-3.0,) * 6, ub=(3.0,) * 6),
        obj_func=lambda x: x @ x,
        minmax="min",
        log_to=None,
    )
    portfolio = IslandEnsemble(
        [
            m.CCPSO2.OriginalCCPSO2(6, 10),
            m.HCC.OriginalHCC(6, 10, block_size=2),
            m.COEA.OriginalCOEA(6, 10),
            m.IPSO.OriginalIPSO(6, capacity=5),
        ],
        seed=13,
        max_evaluations=1000,
        migration_interval=1,
    )
    result = portfolio.solve(problem)
    print(result.fitness, result.optimizer_evaluations, len(result.migration_history))
