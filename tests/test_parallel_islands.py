"""Verify per-island quotas and the synchronous exchange barrier."""

import os
from threading import Barrier, get_ident, local, main_thread

import numpy as np
import pytest
from conftest import verify

from mhensemble import CooperativeEnsemble, IslandEnsemble


@pytest.mark.parametrize("cls", [CooperativeEnsemble, IslandEnsemble])
@pytest.mark.parametrize("mode", ["restart", "stateful"])
@pytest.mark.parametrize("sharing", ["population", "global_best", "archive"])
@pytest.mark.parametrize("reevaluate", [False, True])
def test_same_migration_on_fixed_quotas(problem, models, cls, mode, sharing, reevaluate):
    quotas = [85, 119, 93]
    model = cls(
        [*models, models[0]],
        island_budgets=quotas,
        migration_size=2,
        migration_interval=1,
        selection="random",
        replacement="worst",
        sharing=sharing,
        reevaluate=reevaluate,
        execution_mode=mode,
        seed=5,
        max_evaluations=sum(quotas),
        save_population=True,
    )
    serial = model.solve(problem)
    verify(serial, problem, sum(quotas))
    problem["obj_func"].calls.clear()
    parallel = model.set_params(n_jobs=2).solve(problem)
    verify(parallel, problem, sum(quotas))
    assert parallel.metadata["seeds"] == serial.metadata["seeds"]
    assert list(parallel.metadata["island_limits"].values()) == quotas
    assert parallel.optimizer_evaluations == parallel.metadata["island_limits"]
    assert parallel.migration_history and parallel.migration_history == serial.migration_history
    assert all(e["origin"] == e["source"] for e in parallel.migration_history if e["cycle"] == 1)
    np.testing.assert_array_equal(serial.solution, parallel.solution)
    for name in serial.optimizer_evaluations:

        def snapshots(result, source=name):
            return [e["population"] for e in result.history.populations if e["source"] == source]

        a, b = snapshots(serial), snapshots(parallel)
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("mode", ["restart", "stateful"])
@pytest.mark.parametrize("limit", [1, 7, 22, 26, 103, 221])
def test_implicit_quotas(problem, models, mode, limit):
    r = IslandEnsemble(
        models, n_jobs=3, seed=9, execution_mode=mode, migration_interval=1, max_evaluations=limit
    ).solve(problem)
    verify(r, problem, limit)
    assert sum(r.metadata["island_limits"].values()) == limit
    assert r.optimizer_evaluations == r.metadata["island_limits"]
    if limit == 26:
        assert list(r.optimizer_evaluations.values()) == (
            [12, 14] if mode == "stateful" else [13, 13]
        )


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="Need two available CPUs")
@pytest.mark.parametrize("mode", ["restart", "stateful"])
def test_parallel_workers_and_serial_migration(problem, models, mode):
    state = local()
    gate = Barrier(2, timeout=10)
    workers = set()
    decisions = []

    def objective(x):
        if not hasattr(state, "ready"):
            state.ready = True
            workers.add(get_ident())
            gate.wait()
        return x @ x

    def accept(point, resident):
        decisions.append(get_ident())
        return True

    problem["obj_func"].fn = objective
    result = CooperativeEnsemble(
        models,
        migration_interval=1,
        acceptance=accept,
        replacement="worst",
        execution_mode=mode,
        n_jobs=2,
        max_evaluations=150,
        seed=8,
    ).solve(problem)
    verify(result, problem, 150)
    assert len(workers) == 2 and main_thread().ident not in workers
    assert set(decisions) == {main_thread().ident}


@pytest.mark.parametrize(
    "options",
    [
        dict(diversity_threshold=-1),
        dict(diversity_threshold=float("nan")),
        dict(acceptance="invalid"),
        dict(selection="invalid"),
        dict(replacement="invalid"),
        dict(island_budgets=[1, 2]),
    ],
)
def test_invalid_migration_fails_before_work(models, problem, options):
    with pytest.raises(ValueError):
        CooperativeEnsemble(models, n_jobs=2, max_evaluations=2, **options).solve(problem)
    assert not problem["obj_func"].calls
