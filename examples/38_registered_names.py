"""Use the same qualified class names in Python and benchmark JSON."""

import numpy as np
from mealpy import FloatVar

from mhensemble import IslandEnsemble
from mhensemble.adapters import STATEFUL_BY_NAME


def main():
    specs = [
        {"optimizer": "PSO.CL_PSO", "params": {"epoch": 20, "pop_size": 12}},
        {"optimizer": "GWO.OGWO", "params": {"epoch": 20, "pop_size": 12}},
        {"optimizer": "CEM.OriginalCEM", "params": {"epoch": 20, "pop_size": 12, "n_best": 4}},
    ]
    print("Registered wolf variants", sorted(k for k in STATEFUL_BY_NAME if k.startswith("GWO.")))
    problem = dict(
        bounds=FloatVar((-5.0,) * 5, (5.0,) * 5),
        obj_func=lambda x: np.sum(x * x),
        minmax="min",
        log_to=None,
    )
    result = IslandEnsemble(specs, max_evaluations=240, migration_interval=1, seed=42).solve(
        problem
    )
    print(result.summary(), result.optimizer_evaluations)


if __name__ == "__main__":
    main()
