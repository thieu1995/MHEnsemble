"""Replay a measured publication order with a fresh objective budget."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from mealpy import DE, GWO, PSO, FloatVar

from mhensemble import CooperativeEnsemble


def sphere(x):
    return x @ x


if __name__ == "__main__":
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4), minmax="min", obj_func=sphere, log_to=None
    )
    model = CooperativeEnsemble(
        {
            "swarm": PSO.OriginalPSO(30, 10),
            "de": DE.OriginalDE(30, 12),
            "wolves": GWO.OriginalGWO(30, 16),
        },
        n_jobs=2,
        migration_mode="asynchronous",
        async_order="record",
        parallel_backend=os.getenv("MHE_BACKEND", "thread"),
        migration_interval=1,
        migration_size=2,
        selection="random",
        replacement="worst",
        max_evaluations=450,
        seed=43,
    )
    first = model.solve(problem)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "record.json"
        first.save(path)
        schedule = json.loads(path.read_text(encoding="utf8"))["metadata"]["asynchronous"][
            "schedule"
        ]
    model.set_params(async_order="replay", async_schedule=schedule)
    repeated = model.solve(problem)
    np.testing.assert_array_equal(first.convergence, repeated.convergence)
    assert repeated.migration_history == first.migration_history
    assert repeated.optimizer_contributions == first.optimizer_contributions
    print("Publication order", schedule)
    print("Evaluations across two searches", first.nfe + repeated.nfe)
