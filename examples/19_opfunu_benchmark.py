"""Use a shifted CEC 2014 instance from OPFUNU."""

import os

from mealpy import DE, PSO, FloatVar
from opfunu.cec_based import F12014

from mhensemble import IndependentEnsemble


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    f = F12014(ndim=10)
    problem = dict(
        bounds=FloatVar(lb=f.lb, ub=f.ub), obj_func=f.evaluate, minmax="min", log_to=None
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    model = IndependentEnsemble(models, max_evaluations=budget, seed=42)
    result = model.solve(problem)
    print(result.summary())


if __name__ == "__main__":
    main()
