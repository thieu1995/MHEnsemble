"""Transfer an evaluated point without copying a foreign velocity or visit table."""

import numpy as np
from mealpy import AHA, BA, DBO, SLO, FloatVar

from mhensemble import EvaluationBudget
from mhensemble.adapters import MealpyStepAdapter
from mhensemble.core import ObjectiveEvaluator


def main():
    problem = dict(
        bounds=FloatVar((-4.0,) * 4, (4.0,) * 4),
        obj_func=lambda x: np.dot(x, x),
        minmax="min",
        log_to=None,
    )
    ledger = ObjectiveEvaluator(problem, EvaluationBudget(420))
    sender = MealpyStepAdapter(BA.AdaptiveBA(6, 12)).initialize(evaluator=ledger, seed=21)
    sender.run_steps(2)
    point = sender.finalize()
    for seed, cls in enumerate((AHA.OriginalAHA, DBO.OriginalDBO, SLO.ModifiedSLO)):
        step = MealpyStepAdapter(cls(6, 12)).initialize(evaluator=ledger, seed=seed)
        before = step.get_nfe()
        step.inject_solutions([point])
        assert step.get_nfe() == before
        step.run_steps(3)
        print(cls.__name__, step.finalize().fitness, step.get_nfe())
    print("Total evaluations", ledger.budget.nfe)


if __name__ == "__main__":
    main()
