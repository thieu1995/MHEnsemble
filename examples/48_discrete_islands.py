"""Use encoded routes and bit strings on separate homogeneous islands."""

import mealpy as m
import numpy as np

from mhensemble import IslandEnsemble


def run(cls, bounds, objective, direction):
    problem = dict(bounds=bounds, obj_func=objective, minmax=direction, log_to=None)
    result = IslandEnsemble(
        [cls(epoch=8, pop_size=n) for n in (10, 12)],
        migration_interval=1,
        replacement="worst",
        seed=35,
        max_evaluations=160,
    ).solve(problem)
    print(cls.__name__, result.fitness, result.solution, result.nfe)


if __name__ == "__main__":
    locations = np.random.default_rng(15).normal(size=(10, 2))
    costs = np.linalg.norm(locations[:, None] - locations[None, :], axis=-1)
    run(
        m.ACO.OriginalACO,
        m.PermutationVar(valid_set=tuple(range(10))),
        lambda tour: costs[tour, np.roll(tour, -1)].sum(),
        "min",
    )
    run(m.BSPGA.OriginalBSPGA, m.BinaryVar(n_vars=16), lambda x: x.sum(), "max")
