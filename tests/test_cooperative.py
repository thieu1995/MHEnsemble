import numpy as np
import pytest
from conftest import verify

from mhensemble import CooperativeEnsemble, IslandEnsemble
from mhensemble.migration import topology_matrix


@pytest.mark.parametrize("mode", ["restart", "stateful"])
@pytest.mark.parametrize(
    "selection", ["best", "random", "top_k", "tournament", "diverse", "fitness_distance"]
)
@pytest.mark.parametrize(
    "replacement", ["worst", "random", "most_similar", "only_if_better", "diversity"]
)
def test_exchange(problem, models, mode, selection, replacement):
    result = CooperativeEnsemble(
        models,
        selection=selection,
        replacement=replacement,
        migration_size=2,
        migration_interval=1,
        execution_mode=mode,
        seed=4,
        max_evaluations=119,
    ).solve(problem)
    verify(result, problem, 119)
    assert result.migration_history
    assert sum(e["accepted"] for e in result.migration_history) == sum(
        c["accepted_migrants"] for c in result.optimizer_contributions.values()
    )


@pytest.mark.parametrize(
    "topology",
    ["ring", "bidirectional_ring", "star", "grid", "random", "small_world", "fully_connected"],
)
def test_topologies(topology):
    a = topology_matrix(topology, 7, rng=19)
    assert np.array_equal(a, topology_matrix(topology, 7, rng=19))
    assert not a.diagonal().any()
    if topology != "ring":
        np.testing.assert_array_equal(a, a.T)
    else:
        assert a.sum() == 7 and a[6, 0]


def test_frozen_snapshot(models, problem):
    r = IslandEnsemble(
        models + [models[0]],
        migration_interval=1,
        migration_size=10,
        replacement="worst",
        seed=10,
        max_evaluations=100,
        island_budgets=[30, 40, 30],
    ).solve(problem)
    verify(r, problem, 100)
    assert all(e["source"] == e["origin"] for e in r.migration_history if e["cycle"] == 1)
    assert list(r.optimizer_evaluations.values()) == [30, 40, 30]


@pytest.mark.parametrize("mode", ["restart", "stateful"])
@pytest.mark.parametrize("limit", [1, 11, 21, 26, 83])
def test_partial(models, problem, limit, mode):
    r = IslandEnsemble(
        models,
        execution_mode=mode,
        migration_interval=1,
        seed=0,
        max_evaluations=limit,
        reevaluate=True,
    ).solve(problem)
    verify(r, problem, limit)
    assert r.nfe == limit
