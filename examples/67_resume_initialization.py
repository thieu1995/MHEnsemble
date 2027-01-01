"""Resume the native multi-population initializer of a tree optimizer."""

from mealpy import TPO, FloatVar

from mhensemble.adapters import MealpyStepAdapter

if __name__ == "__main__":
    calls = []

    def sphere(x):
        calls.append(x.copy())
        return x @ x

    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4), minmax="min", obj_func=sphere, log_to=None
    )
    step = MealpyStepAdapter(TPO.DevTPO(5, 12))
    initial = step.initialization_cost_for(problem)
    step.initialize(problem, seed=12, max_evaluations=3)
    optimizer = step.model
    assert step.can_resume and not step.get_population()
    print("Best during initialization", step.get_best().fitness)
    completed = step.resume(max_evaluations=initial - 1)
    assert not completed
    completed = step.resume(max_evaluations=initial)
    assert completed
    assert step.epoch == 0 and step.model is optimizer
    assert len(calls) == step.get_nfe() == initial
    print("Completed initialization", initial, "calls")
    completed = step.resume(max_evaluations=initial * 10)
    assert completed
    step.run_steps(4)
    print("Total calls", len(calls), "fitness", step.finalize().fitness)
