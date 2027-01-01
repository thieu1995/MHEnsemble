"""Check barrier semantics, deterministic inputs and exact two-level budgets."""

import os
from threading import Barrier, get_ident, local, main_thread

import numpy as np
import pytest
from conftest import verify

from mhensemble import StackingEnsemble, WeightedEnsemble
from mhensemble.adapters import OptimizerAdapter


def portfolio(models, kind, **kwargs):
    if kind == "weighted":
        return WeightedEnsemble(models, weighting="rank", **kwargs)
    return StackingEnsemble(models, models[0], stacking_strategy=kind, reserve=31, **kwargs)


@pytest.mark.parametrize("kind", ["weighted", "weights", "blocks", "elite_population", "archive"])
@pytest.mark.parametrize("mode", ["black_box", "stateful"])
@pytest.mark.parametrize("flat", [True, False])
def test_parallel_matches_serial_base_and_final_search(problem, models, kind, mode, flat):
    counter = problem["obj_func"]
    if flat:
        counter.fn = lambda x: 1.0
    else:
        problem["minmax"] = "max"
    model = portfolio(
        models,
        kind,
        execution_mode=mode,
        max_evaluations=121,
        seed=133,
        archive_tolerance=0,
        archive_size=11,
        min_budget=7,
        budget_ratios=[1, 3],
        redistribute=False,
    )
    serial = model.solve(problem)
    verify(serial, problem, 121)
    final_size = 1 if kind == "weighted" else 31
    expected = np.array([x for x, _ in counter.calls[-final_size:]])
    counter.calls.clear()
    result = model.set_params(n_jobs=2).solve(problem)
    verify(result, problem, 121)
    assert result.nfe == 121
    assert result.optimizer_evaluations == serial.optimizer_evaluations
    quotas = result.metadata["base_quotas"]
    assert sum(quotas.values()) == 121 - final_size
    assert quotas["OriginalPSO"] < quotas["OriginalDE"]
    for k, q in quotas.items():
        assert q == result.optimizer_evaluations[k]
    assert result.metadata["seeds"] == serial.metadata["seeds"]
    np.testing.assert_array_equal(result.solution, serial.solution)
    np.testing.assert_array_equal([x for x, _ in counter.calls[-final_size:]], expected)
    np.testing.assert_array_equal(
        [p.solution for p in result.archive], [p.solution for p in serial.archive]
    )


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="Need two available workers")
@pytest.mark.parametrize("kind", ["weighted", "elite_population"])
def test_workers_reach_objective_concurrently_and_join_before_refinement(problem, models, kind):
    barrier = Barrier(2, timeout=10)
    state = local()
    threads = []

    def objective(x):
        threads.append(get_ident())
        if get_ident() != main_thread().ident and not hasattr(state, "started"):
            state.started = True
            barrier.wait()
        return x @ x

    problem["obj_func"].fn = objective
    r = portfolio(models, kind, n_jobs=2, seed=3, max_evaluations=101).solve(problem)
    verify(r, problem, 101)
    stop = sum(r.metadata["base_quotas"].values())
    assert len(set(threads[:stop])) == 2
    assert set(threads[stop:]) == {main_thread().ident}


class SerialOnly(OptimizerAdapter):
    def search(self, problem, seed, starting_solutions):
        problem.obj_func(np.zeros(problem.n_dims))


@pytest.mark.parametrize("kind", ["weighted", "weights"])
def test_infeasible_minimum_before_search(problem, models, kind):
    with pytest.raises(ValueError, match="minimum"):
        portfolio(models, kind, n_jobs=2, min_budget=30, max_evaluations=60).solve(problem)
    assert not problem["obj_func"].calls


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="Need two available workers")
@pytest.mark.parametrize("kind", ["weighted", "weights"])
def test_unsafe_base_before_search(problem, models, kind):
    with pytest.raises(ValueError, match="parallel_safe"):
        portfolio([models[0], SerialOnly(10)], kind, n_jobs=2).solve(problem)
    assert not problem["obj_func"].calls
