"""Independently measure a serial reference and two process-based portfolios."""

import multiprocessing as mp
import os

import numpy as np
from mealpy import DE, GWO, PSO, WOA, FloatVar

from mhensemble import CooperativeEnsemble


class MeasuredSphere:
    """Keep the count and the best observed score outside the optimizer ledger."""

    def __init__(self):
        ctx = mp.get_context("spawn")
        self.calls = ctx.Value("q", 0)
        self.best = ctx.Value("d", np.inf)

    def __call__(self, x):
        value = np.sum(x**2)
        with self.calls.get_lock():
            self.calls.value += 1
            self.best.value = min(value, self.best.value)
        return value


def audit(budget, workers):
    """Compare four equal island quotas without assuming a fixed asynchronous trajectory."""
    if budget < 4:
        raise ValueError("Allow at least one call per island")
    models = [
        cls(epoch=500, pop_size=30)
        for cls in (PSO.OriginalPSO, DE.OriginalDE, GWO.OriginalGWO, WOA.OriginalWOA)
    ]
    quotas = [budget // 4 + int(i < budget % 4) for i in range(4)]
    model = CooperativeEnsemble(
        models,
        topology="ring",
        migration_interval=10,
        migration_size=3,
        island_budgets=quotas,
        max_evaluations=budget,
        seed=42,
    )
    reference = None
    for backend, mode, jobs in [
        ("thread", "synchronous", 1),
        ("process", "synchronous", workers),
        ("process", "asynchronous", workers),
    ]:
        objective = MeasuredSphere()
        problem = dict(
            bounds=FloatVar((-10.0,) * 30, (10.0,) * 30),
            minmax="min",
            obj_func=objective,
            log_to=None,
        )
        result = model.set_params(parallel_backend=backend, migration_mode=mode, n_jobs=jobs).solve(
            problem
        )
        assert objective.calls.value == result.nfe == sum(result.optimizer_evaluations.values())
        assert result.nfe == sum(item["used"] for item in result.allocation_history) <= budget
        assert objective.best.value == result.fitness == np.sum(result.solution**2)
        if reference is None:
            reference = result
        elif mode == "synchronous":
            np.testing.assert_array_equal(reference.solution, result.solution)
            assert reference.migration_history == result.migration_history
            assert reference.metadata["seeds"] == result.metadata["seeds"]
        else:
            traffic = result.metadata["asynchronous"]
            assert traffic["sent"] == sum(
                traffic[k] for k in ("delivered", "superseded", "expired")
            )
            print(traffic)
        print(backend, mode, result.nfe, result.fitness, len(result.migration_history))


if __name__ == "__main__":
    audit(int(os.getenv("MHE_BUDGET", "2400")), int(os.getenv("MHE_WORKERS", "2")))
