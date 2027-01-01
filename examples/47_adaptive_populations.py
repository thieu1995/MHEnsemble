"""Follow population size changes without restarting either DE variant."""

import mealpy as m

from mhensemble.adapters import MealpyStepAdapter

if __name__ == "__main__":
    problem = dict(
        bounds=m.FloatVar(lb=(-5.0,) * 4, ub=(5.0,) * 4),
        obj_func=lambda x: x @ x,
        minmax="min",
        log_to=None,
    )
    for model in (m.DE.SAP_DE(6, 12), m.EnMODE.OriginalEnMODE(6, 12), m.J2020.OriginalJ2020(6, 12)):
        step = MealpyStepAdapter(model).initialize(problem, seed=32, max_evaluations=200)
        sizes = [len(step.get_population())]
        while step.step():
            sizes.append(len(step.get_population()))
        print(step.name, sizes, step.get_nfe(), step.finalize().fitness)
