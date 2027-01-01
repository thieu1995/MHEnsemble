"""Give unused search calls to the next stage when progress stalls."""

from mealpy import DE, PSO, FloatVar

from mhensemble import SequentialEnsemble

if __name__ == "__main__":
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4),
        minmax="min",
        obj_func=lambda x: x @ x,
        log_to=None,
    )
    model = SequentialEnsemble(
        [PSO.OriginalPSO(40, 12), DE.OriginalDE(40, 12)],
        order=[0, 1, 0],
        stage_patience=[18, 20, None],
        stage_budgets=[120, 120, 60],
        execution_mode="stateful",
        max_evaluations=300,
        seed=17,
    )
    result = model.solve(problem)
    for stage in result.metadata["stages"]:
        print(stage["source"], stage["requested"], stage["used"], stage["best"].fitness)
    print(result.summary())
