"""Pause mid-epoch and continue an island run from a JSON journal."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import IslandEnsemble


def model():
    return IslandEnsemble(
        [PSO.OriginalPSO(30, 10), DE.OriginalDE(30, 12)],
        max_evaluations=200,
        seed=42,
        migration_interval=1,
        replacement="worst",
        reevaluate=True,
    )


if __name__ == "__main__":
    calls = []

    def sphere(x):
        calls.append(x.copy())
        return x @ x

    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4), minmax="min", obj_func=sphere, log_to=None
    )
    with TemporaryDirectory() as directory:
        path = Path(directory) / "sphere.json"
        options = dict(checkpoint_path=path, objective_id="sphere-4d-v1")
        paused = model().solve(problem, pause_after=75, checkpoint_interval=25, **options)
        assert paused.termination_reason == "checkpoint" and len(calls) == paused.nfe == 75
        result = model().resume(problem, **options)
        assert result.nfe == len(calls) == 200
        direct = model().solve(dict(problem, obj_func=lambda x: x @ x))
        np.testing.assert_array_equal(result.convergence, direct.convergence)
        assert result.migration_history == direct.migration_history
        print(result.metadata["checkpoint"], result.fitness)
