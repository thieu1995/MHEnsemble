"""An expensive initializer or epoch must not consume another arm's reservation."""

import pytest
from conftest import verify
from mealpy import DE, GPSO

from mhensemble import (
    AdaptiveEnsemble,
    BanditEnsemble,
    CooperativeEnsemble,
    IslandEnsemble,
    LearnedEnsemble,
)


@pytest.mark.parametrize(
    "cls",
    [
        AdaptiveEnsemble,
        BanditEnsemble,
        CooperativeEnsemble,
        IslandEnsemble,
        LearnedEnsemble,
    ],
)
@pytest.mark.parametrize("direction", ["min", "max"])
def test_variable_initialization_cost(problem, cls, direction):
    problem["minmax"] = direction
    models = [GPSO.OriginalGPSO(10, 12), DE.OriginalDE(10, 12)]
    result = cls(models, max_evaluations=24, seed=3).solve(problem)
    verify(result, problem, 24)
    assert result.metadata["partial_initialization"]
    assert list(result.optimizer_evaluations.values()) == [12, 12]


@pytest.mark.parametrize("cls", [AdaptiveEnsemble, LearnedEnsemble, BanditEnsemble])
@pytest.mark.parametrize("mode", ["stateful", "restart"])
@pytest.mark.parametrize("budget", [23, 26, 29, 30])
def test_fair_warmup_at_partial_boundary(problem, models, cls, mode, budget):
    opts = dict(selection_interval=15) if cls is BanditEnsemble else dict(warmup_budget=15)
    result = cls(models, **opts, execution_mode=mode, max_evaluations=budget, seed=7).solve(problem)
    verify(result, problem, budget)
    assert result.metadata["warmup_targets"] == result.optimizer_evaluations
    assert result.nfe == budget
    state = result.metadata["bandit"] if cls is BanditEnsemble else result.metadata
    assert state["warmup_truncated"] == (budget < 30)
    if mode == "stateful":
        assert result.optimizer_evaluations["OriginalDE"] >= 12
    if budget == 30:
        assert list(result.optimizer_evaluations.values()) == [15, 15]


@pytest.mark.parametrize("cls", [AdaptiveEnsemble, LearnedEnsemble])
def test_top_up_reserves_the_last_call(problem, models, cls):
    result = cls(models, warmup_budget=13, max_evaluations=26, seed=2).solve(problem)
    verify(result, problem, 26)
    assert list(result.optimizer_evaluations.values()) == [13, 13]
    assert [event["used"] for event in result.history.selections] == [10, 12, 3, 1]


@pytest.mark.parametrize(
    ("cls", "options"),
    [
        (AdaptiveEnsemble, dict(allocation="missing")),
        (AdaptiveEnsemble, dict(allocation="softmax", temperature=0)),
        (BanditEnsemble, dict(normalization="unknown")),
        (BanditEnsemble, dict(reward_scale=float("nan"))),
        (BanditEnsemble, dict(policy="softmax", temperature=float("inf"))),
    ],
)
def test_invalid_rule_fails_before_any_measurements(problem, models, cls, options):
    with pytest.raises(ValueError):
        cls(models, max_evaluations=1, **options).solve(problem)
    assert not problem["obj_func"].calls
