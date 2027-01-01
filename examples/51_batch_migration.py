"""Transfer two observed points before the receiver ranks its elite again."""

import mealpy as m

from mhensemble import EvaluationBudget, ObjectiveEvaluator
from mhensemble.adapters import MealpyStepAdapter


def main():
    problem = dict(
        bounds=m.FloatVar(lb=(-3.0,) * 6, ub=(6.0,) * 6),
        obj_func=lambda x: (x - 0.5) @ (x - 0.5),
        minmax="min",
        log_to=None,
    )
    ledger = ObjectiveEvaluator(problem, EvaluationBudget(800))
    models = (
        m.HCC.OriginalHCC(8, 12, block_size=2),
        m.CCPSO2.OriginalCCPSO2(8, 12),
        m.AEMNA.OriginalAEMNA(8, 12),
    )
    first, second, receiver = [
        MealpyStepAdapter(model).initialize(evaluator=ledger, seed=seed)
        for model, seed in zip(models, (11, 12, 13), strict=True)
    ]
    for _ in range(7):
        for search in (first, second, receiver):
            search.step()
        # All three use the same deterministic objective and evaluation context.
        incoming = [first.get_best(), second.get_best()]
        before = ledger.budget.nfe
        size = len(receiver.get_population())
        with receiver.migration_batch():
            for slot, point in zip((size - 1, size - 2), incoming, strict=True):
                receiver.inject_solutions([point], [slot])
        assert ledger.budget.nfe == before
    receiver.step()
    for search in (first, second, receiver):
        search.finalize()
    print(ledger.best.fitness, ledger.budget.nfe, ledger.budget.counts)


if __name__ == "__main__":
    main()
