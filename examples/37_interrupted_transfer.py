"""Audit a black-box transfer after stopping a tug-of-war search mid-epoch."""

from mealpy import DE, TWO, FloatVar

from mhensemble import SequentialEnsemble


def main():
    calls = []

    def sphere(x):
        value = x @ x
        calls.append((x.copy(), value))
        return value

    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4), obj_func=sphere, minmax="min", log_to=None
    )
    model = SequentialEnsemble(
        [TWO.OriginalTWO(5, 12), DE.OriginalDE(5, 12)],
        transfer="population",
        stage_budgets=[13, 12],
        max_evaluations=25,
        seed=8,
    )
    result = model.solve(problem)
    measured = {(x.tobytes(), value) for x, value in calls[:13]}
    assert all((x.tobytes(), value) in measured for x, value in calls[13:])
    print(result.summary())
    print("Transfers from completed observations", result.metadata["interrupted_transfers"])


if __name__ == "__main__":
    main()
