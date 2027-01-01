"""Share one call limit across two tasks and transfer a unit chromosome."""

import mealpy as m

from mhensemble.adapters import MealpyMultitaskStepAdapter

if __name__ == "__main__":
    problems = [
        dict(
            bounds=m.FloatVar(lb=(-4.0,) * 3, ub=(4.0,) * 3),
            minmax="min",
            obj_func=lambda x: x @ x,
            log_to=None,
        ),
        dict(
            bounds=m.FloatVar(lb=(-5.0,) * 6, ub=(5.0,) * 6),
            minmax="max",
            obj_func=lambda x: -((x - 1.0) @ (x - 1.0)),
            log_to=None,
        ),
    ]
    for cls in (m.MFEA.OriginalMFEA, m.MFEA.OriginalMFEAII):
        step = MealpyMultitaskStepAdapter(cls(epoch=10, pop_size=12))
        step.initialize(problems, seed=14, max_evaluations=140)
        step.run_steps(3)
        step.inject_chromosomes(1, step.get_chromosomes(0)[:1])
        step.run_steps(7)
        print(step.model.get_name(), step.get_nfe(), [p.fitness for p in step.finalize()])
