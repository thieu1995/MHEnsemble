"""Reserve calls for two different population sizes under a tight budget."""

from mealpy import DE, PSO, FloatVar

from mhensemble import AdaptiveEnsemble, BanditEnsemble

if __name__ == "__main__":
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4),
        minmax="min",
        obj_func=lambda x: x @ x,
        log_to=None,
    )
    optimizers = [PSO.OriginalPSO(20, 10), DE.OriginalDE(20, 12)]
    for model in (
        AdaptiveEnsemble(optimizers, warmup_budget=13, max_evaluations=26, seed=7),
        BanditEnsemble(optimizers, selection_interval=15, max_evaluations=30, seed=7),
    ):
        result = model.solve(problem)
        print(result.metadata["ensemble"], result.metadata["warmup_targets"])
        print(result.optimizer_evaluations, result.fitness)
