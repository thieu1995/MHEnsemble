"""Stepped one-shot portfolios retain measured incumbents at exact cutoffs."""

import numpy as np
import pytest
from conftest import Counter, verify

import mhensemble as mh
from mhensemble.adapters import OptimizerAdapter


def portfolio(models, kind, **kwargs):
    if kind == "independent":
        return mh.IndependentEnsemble(models, **kwargs)
    if kind == "weighted":
        return mh.WeightedEnsemble(models, weighting="rank", **kwargs)
    if kind == "sequential":
        return mh.SequentialEnsemble(models, order=[0, 1, 0], **kwargs)
    return mh.StackingEnsemble(models, models[0], stacking_strategy=kind, **kwargs)


@pytest.mark.parametrize(
    "kind",
    ["independent", "weighted", "sequential", "elite_population", "archive", "weights", "blocks"],
)
@pytest.mark.parametrize("direction", ["min", "max"])
@pytest.mark.parametrize("budget", [1, 17, 107, 241])
def test_stepped_search(kind, direction, budget, models, problem):
    problem["minmax"] = direction
    model = portfolio(models, kind, execution_mode="stateful", seed=17, max_evaluations=budget)
    result = model.solve(problem)
    verify(result, problem, budget)
    assert result.nfe == budget
    assert result.metadata["stateful_runs"]
    if kind == "sequential" and budget > 17:
        assert len(result.metadata["stateful_runs"]["OriginalPSO"]) == 2
    if kind in ("weights", "blocks") and budget > 17:
        assert result.optimizer_results["@final"].solution.shape == (4,)
        assert all(p.solution.shape == (4,) for p in result.archive)
    problem["obj_func"] = Counter()
    repeat = model.solve(problem)
    np.testing.assert_array_equal(repeat.convergence, result.convergence)
    assert repeat.optimizer_evaluations == result.optimizer_evaluations
    assert all(m.pop is None for m in models)


@pytest.mark.parametrize(
    "kind",
    ["independent", "weighted", "sequential", "elite_population", "archive", "weights", "blocks"],
)
def test_modes_match_complete_base_generations(kind, models, problem):
    # A multiple of both population sizes avoids partial transfers.
    budget = 121 if kind == "weighted" else 120
    if kind in ("elite_population", "weights", "archive", "blocks"):
        budget = 180
    kwargs = dict(max_evaluations=budget, seed=8)
    if budget == 180:
        kwargs["reserve"] = 60
    if kind == "sequential":
        kwargs["stage_budgets"] = [40, 60, 20]
    model = portfolio(models, kind, **kwargs)
    a = model.solve(problem)
    calls = problem["obj_func"].calls
    problem["obj_func"] = Counter()
    b = model.set_params(execution_mode="stateful").solve(problem)
    np.testing.assert_array_equal([x for x, _ in calls], [x for x, _ in problem["obj_func"].calls])
    np.testing.assert_array_equal(a.convergence, b.convergence)
    assert a.optimizer_evaluations == b.optimizer_evaluations


def test_incompatible_final_fails_before_base_search(models, problem):
    class Point(OptimizerAdapter):
        def search(self, problem, seed, starting_solutions):
            problem.obj_func(np.zeros(4))

    with pytest.raises(ValueError, match="Unregistered stateful"):
        mh.StackingEnsemble(models, Point(1), execution_mode="stateful").solve(problem)
    assert not problem["obj_func"].calls


def test_stage_interruption_and_full_population(models, problem):
    model = mh.IndependentEnsemble(
        [models[0]], execution_mode="stateful", max_evaluations=23, save_population=True, seed=13
    )
    result = model.solve(problem)
    assert result.metadata["stateful_runs"]["OriginalPSO"] == [{"epochs": 1, "interrupted": True}]
    assert len(result.history.populations[0]["population"]) == 10
    assert len(result.metadata["native_convergence"]["OriginalPSO"][0]) == 1
    verify(result, problem, 23)
