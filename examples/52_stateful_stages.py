"""Step each search to a strict per-stage ceiling, including a weight refiner."""

from mealpy import DE, GWO, PSO, FloatVar

from mhensemble import IndependentEnsemble, SequentialEnsemble, StackingEnsemble, WeightedEnsemble


def main():
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4),
        minmax="min",
        obj_func=lambda x: x @ x,
        log_to=None,
    )
    base = [PSO.OriginalPSO(30, 10), DE.OriginalDE(30, 12)]
    for model in (
        IndependentEnsemble(base),
        WeightedEnsemble(base, weighting="rank"),
        SequentialEnsemble(base, order=[0, 1, 0]),
        StackingEnsemble(base, GWO.OriginalGWO(12, 10), "weights"),
    ):
        model.set_params(execution_mode="stateful", max_evaluations=187, seed=42)
        result = model.solve(problem)
        print(type(model).__name__, result.fitness, result.nfe, result.metadata["stateful_runs"])


if __name__ == "__main__":
    main()
