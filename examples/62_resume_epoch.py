"""Complete a PSO epoch across two budget stops on the same optimizer."""

import numpy as np
from mealpy import PSO, FloatVar

from mhensemble.adapters import MealpyStepAdapter

if __name__ == "__main__":
    calls = []

    def sphere(x):
        calls.append(x.copy())
        return x @ x

    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4), obj_func=sphere, minmax="min", log_to=None
    )
    model = PSO.OriginalPSO(5, 12)
    step = MealpyStepAdapter(model).initialize(problem, seed=17, max_evaluations=27)
    optimizer = step.model
    step.run_steps(5)
    assert step.can_resume and len(calls) == 27
    for total in (31, 72):
        completed = step.resume(max_evaluations=total)
        print("Completed epoch", completed, "calls", step.get_nfe())
    step.run_steps(5)
    best = step.finalize()
    assert step.model is optimizer and step.get_nfe() == len(calls) == 72
    direct = MealpyStepAdapter(model).initialize(dict(problem, obj_func=lambda x: x @ x), seed=17)
    direct.run_steps(5)
    np.testing.assert_array_equal(best.solution, direct.finalize().solution)
    print("Final fitness", best.fitness)
