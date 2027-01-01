"""Explicit post-initialization transfer for solvers that overwrite starting rows."""

import numpy as np
import pytest
from conftest import verify
from mealpy import CLCO, PSS, TPO

from mhensemble import (
    AdaptiveEnsemble,
    BanditEnsemble,
    CooperativeEnsemble,
    IslandEnsemble,
    LearnedEnsemble,
    SequentialEnsemble,
    StackingEnsemble,
)
from mhensemble.adapters import MealpyStepAdapter, capabilities

INITIALIZERS = [TPO.DevTPO, CLCO.OriginalCLCO, PSS.OriginalPSS]


@pytest.mark.parametrize("cls", INITIALIZERS)
@pytest.mark.parametrize("direction", ["min", "max"])
def test_transfer_observations_and_next_step(problem, cls, direction):
    problem["minmax"] = direction
    if direction == "max":
        problem["obj_func"].fn = lambda x: -(x @ x)
    step = MealpyStepAdapter(cls(8, 12))
    caps = capabilities(cls(8, 12))
    assert not caps.restart_transfer and caps.post_initialization_transfer
    with pytest.raises(RuntimeError):
        step.inject_starts([np.zeros(4)])
    step.initialize(problem, seed=9)
    assert step.inject_starts([np.zeros(4), np.full(4, 0.1)]) == 2
    assert len(problem["obj_func"].calls) == step.initialization_cost + 2
    assert step.get_best().fitness == 0
    assert step.step()
    assert step.get_nfe() == len(problem["obj_func"].calls)
    with pytest.raises(RuntimeError):
        step.inject_starts([np.zeros(4)])


@pytest.mark.parametrize("cls", INITIALIZERS)
@pytest.mark.parametrize("remaining", [0, 1, 50])
def test_exact_cost_and_partial_starts(cls, remaining, models, problem):
    second = cls(10, 12)
    initial = MealpyStepAdapter(second).initialization_cost
    budget = 40 + initial + remaining
    result = SequentialEnsemble(
        [models[0], second],
        transfer="top_k",
        top_k=3,
        native_transfer="inject",
        stage_budgets=[40, budget - 40],
        execution_mode="stateful",
        seed=3,
        max_evaluations=budget,
    ).solve(problem)
    verify(result, problem, budget)
    assert result.nfe == budget
    assert result.metadata["native_transfers"][cls.__name__] == [
        {"requested": 3, "installed": min(3, remaining)}
    ]
    if remaining:
        first = result.metadata["stages"][0]["best"].solution
        np.testing.assert_array_equal(problem["obj_func"].calls[40 + initial][0], first)


@pytest.mark.parametrize("cls", INITIALIZERS)
@pytest.mark.parametrize("strategy", ["archive", "elite_population"])
def test_stacking_preserves_refiner_initialization(problem, models, cls, strategy):
    result = StackingEnsemble(
        models,
        cls(20, 12),
        strategy,
        native_transfer="inject",
        execution_mode="stateful",
        max_evaluations=230,
        reserve=130,
        seed=4,
    ).solve(problem)
    verify(result, problem, 230)
    event = result.metadata["native_transfers"]["@final"][0]
    assert event["installed"] == event["requested"] > 0
    assert result.metadata["stateful_runs"]["@final"][0]["epochs"] > 0


@pytest.mark.parametrize("cls", INITIALIZERS)
@pytest.mark.parametrize("strategy", [IslandEnsemble, CooperativeEnsemble])
def test_fresh_restart_then_injection(problem, models, cls, strategy):
    model = strategy(
        [cls(20, 12), models[1]],
        migration_interval=1,
        replacement="worst",
        execution_mode="restart",
        native_transfer="inject",
        seed=11,
        max_evaluations=400,
        n_jobs=2,
        island_budgets=[240, 160],
    )
    result = model.solve(problem)
    verify(result, problem, 400)
    assert result.nfe == 400
    assert "stateful_runs" not in result.metadata
    transfers = result.metadata["native_transfers"][cls.__name__]
    assert transfers[0]["installed"] == 12
    seeds = result.metadata["seeds"][cls.__name__]
    assert len(set(seeds)) == len(transfers) + 1
    assert any(e["provenance"] and e["source"] == cls.__name__ for e in result.history.global_best)


@pytest.mark.parametrize("strategy", [AdaptiveEnsemble, BanditEnsemble, LearnedEnsemble])
def test_online_restart_can_reuse_special_populations(problem, strategy):
    class Utility:
        def predict(self, rows):
            return np.ones(len(rows))

    options = {"estimator": Utility()} if strategy is LearnedEnsemble else {}
    result = strategy(
        [PSS.OriginalPSS(30, 10)],
        execution_mode="restart",
        native_transfer="inject",
        max_evaluations=131,
        seed=11,
        **options,
    ).solve(problem)
    verify(result, problem, 131)
    assert result.metadata["native_transfers"]["OriginalPSS"][0]["installed"] == 10


def test_preflight_rejects_implicit_strategy_change(models, problem):
    special = PSS.OriginalPSS(10, 12)
    for model in (
        SequentialEnsemble([models[0], special], execution_mode="stateful"),
        StackingEnsemble(models, special),
        IslandEnsemble([special, models[0]], execution_mode="restart"),
        SequentialEnsemble([models[0], special], native_transfer="inject"),
        IslandEnsemble([special], native_transfer="unknown"),
    ):
        with pytest.raises(ValueError, match="native_transfer"):
            model.solve(problem)
    assert not problem["obj_func"].calls


def test_stage_patience_applies_during_injection(problem, models):
    problem["obj_func"].fn = lambda x: 1.0
    result = SequentialEnsemble(
        [models[0], PSS.OriginalPSS(10, 12)],
        native_transfer="inject",
        execution_mode="stateful",
        transfer="top_k",
        stage_patience=[None, 12],
        max_evaluations=100,
        seed=3,
    ).solve(problem)
    verify(result, problem, 100)
    assert result.nfe == 63
    assert result.metadata["native_transfers"]["OriginalPSS"][0]["installed"] == 1
    assert result.metadata["stages"][1]["stopped"]
