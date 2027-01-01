"""Recover an interrupted concurrent island search from a shared JSON journal."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from mealpy import DE, GWO, PSO, FloatVar

from mhensemble import CooperativeEnsemble


def sphere(x):
    return x @ x


def model():
    return CooperativeEnsemble(
        [PSO.OriginalPSO(50, 10), DE.OriginalDE(50, 12), GWO.OriginalGWO(50, 16)],
        parallel_backend=os.getenv("MHE_BACKEND", "thread"),
        n_jobs=2,
        migration_mode="asynchronous",
        async_order="deterministic",
        migration_interval=1,
        selection="random",
        replacement="worst",
        reevaluate=True,
        seed=27,
        max_evaluations=350,
    )


if __name__ == "__main__":
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4), minmax="min", obj_func=sphere, log_to=None
    )
    with TemporaryDirectory() as directory:
        options = dict(checkpoint_path=Path(directory) / "islands.json", objective_id="sphere-v1")
        paused = model().solve(problem, pause_after=101, **options)
        assert paused.nfe == 101 and paused.termination_reason == "checkpoint"
        resumed = model().resume(problem, **options)
        assert resumed.metadata["checkpoint"]["new_evaluations"] == 249
        reference = model().solve(problem)
        np.testing.assert_array_equal(reference.convergence, resumed.convergence)
        assert reference.migration_history == resumed.migration_history
        print(resumed.metadata["checkpoint"], resumed.fitness)
