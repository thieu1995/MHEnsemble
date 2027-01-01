"""Inspect the last completed population and best partial observation."""

import numpy as np
from mealpy import AGTO, GTO, MRFO, FloatVar

from mhensemble.adapters import MealpyStepAdapter


def main():
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4),
        obj_func=lambda x: np.sum(x**2),
        minmax="min",
        log_to=None,
    )
    for cls in [AGTO.OriginalAGTO, GTO.OriginalGTO, MRFO.OriginalMRFO]:
        step = MealpyStepAdapter(cls(epoch=10, pop_size=12))
        step.initialize(problem, max_evaluations=26, seed=13)
        step.run_steps(2)
        best = step.finalize()
        print(cls.__name__, step.get_nfe(), "calls,", step.epoch, "completed epochs")
        print("Last population best", min(p.fitness for p in step.get_population()))
        print("Best observation", best.fitness)


if __name__ == "__main__":
    main()
