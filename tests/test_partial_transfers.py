"""An interruption must never transfer a position paired with stale fitness."""

import mealpy as m
import numpy as np
import pytest
from conftest import Counter, registered_model, verify

from mhensemble import SequentialEnsemble
from mhensemble.adapters import STATEFUL_CLASSES, MealpyAdapter, MealpyStepAdapter


@pytest.mark.parametrize("cls", STATEFUL_CLASSES)
def test_interrupted_population_contains_only_measured_pairs(cls, problem):
    native = registered_model(cls)
    cap = MealpyStepAdapter(native).initialization_cost_for(problem) + 2
    adapter = MealpyAdapter(native)
    result = adapter.solve(problem, max_evaluations=cap, seed=11)
    calls = problem["obj_func"].calls
    measured = {(x.tobytes(), y) for x, y in calls}
    assert adapter.nfe == len(calls) == cap
    assert result.fitness == min(y for _, y in calls)
    assert adapter.population
    for position, fitness in adapter.population:
        assert (np.asarray(position, dtype=float).tobytes(), fitness) in measured


@pytest.mark.parametrize(
    "cls,limit", [(m.TWO.OriginalTWO, 13), (m.TWO.EnhancedTWO, 25), (m.FFA.MLFA_GD, 14)]
)
@pytest.mark.parametrize("direction", ["min", "max"])
def test_transfer_uses_repaired_measurements_and_preserves_best(cls, limit, direction, problem):
    problem["repair"] = lambda x: np.clip(x, -2, 2)
    problem["minmax"] = direction
    adapter = MealpyAdapter(cls(4, 12))
    result = adapter.solve(problem, seed=8, max_evaluations=limit)
    assert adapter.population_source == "observations"
    assert len(adapter.population) == 12
    assert adapter.population[0][1] == result.fitness
    np.testing.assert_array_equal(adapter.population[0][0], result.solution)
    assert all(np.max(np.abs(x)) <= 2 and y == x @ x for x, y in adapter.population)
    problem["obj_func"] = Counter()
    adapter.solve(problem, seed=8, max_evaluations=1000)
    assert adapter.population_source == "native"
    for (x, y), agent in zip(adapter.population, adapter.model.pop, strict=True):
        np.testing.assert_array_equal(x, agent.solution)
        assert y == agent.target.fitness


def test_chained_stage_never_receives_unevaluated_positions(problem):
    model = SequentialEnsemble(
        [m.TWO.OriginalTWO(5, 12), m.DE.OriginalDE(5, 12)],
        transfer="population",
        stage_budgets=[13, 12],
        max_evaluations=25,
        seed=8,
        save_history=False,
    )
    result = model.solve(problem)
    calls = problem["obj_func"].calls
    observed = {(x.tobytes(), y) for x, y in calls[:13]}
    assert all((x.tobytes(), y) in observed for x, y in calls[13:])
    assert result.metadata["interrupted_transfers"] == {"OriginalTWO": [13]}
    assert result.nfe == len(calls) == 25
    assert result.fitness == min(y for _, y in calls)


def test_unregistered_subclass_is_conservative_on_interruption(problem):
    class CustomTWO(m.TWO.OriginalTWO):
        """Native solver with no registered migration contract."""

    model = SequentialEnsemble(
        [CustomTWO(5, 12), m.DE.OriginalDE(5, 12)],
        stage_budgets=[3, 12],
        transfer="population",
        max_evaluations=15,
        seed=5,
    )
    result = model.solve(problem)
    verify(result, problem, 15)
    assert result.metadata["interrupted_transfers"] == {"CustomTWO": [3]}
