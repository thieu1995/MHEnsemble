"""Use disjoint quotas in two base searches, then combine their results."""

from mealpy import DE, GWO, PSO, FloatVar

from mhensemble import StackingEnsemble, WeightedEnsemble

if __name__ == "__main__":
    problem = dict(
        bounds=FloatVar((-5.0,) * 6, (5.0,) * 6),
        minmax="min",
        obj_func=lambda x: x @ x,
        log_to=None,
    )
    models = [PSO.OriginalPSO(50, 10), DE.OriginalDE(50, 12)]
    options = dict(
        n_jobs=2,
        execution_mode="stateful",
        seed=10,
        max_evaluations=301,
        budget_ratios=[1, 2],
        min_budget=12,
        redistribute=False,
    )
    for ensemble in (
        WeightedEnsemble(models, weighting="softmax", **options),
        StackingEnsemble(models, GWO.OriginalGWO(20, 10), "blocks", reserve=91, **options),
    ):
        result = ensemble.solve(problem)
        print(result.metadata["base_quotas"], result.optimizer_evaluations, result.fitness)
