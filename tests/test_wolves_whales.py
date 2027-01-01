"""Leader pools, sorted slots, and the extra opposition population."""

import numpy as np
import pytest
from mealpy import GWO, WOA

from mhensemble import IslandEnsemble
from mhensemble.adapters import MealpyStepAdapter, capabilities


def test_gwo_promotes_leader(problem):
    step = MealpyStepAdapter(GWO.OriginalGWO(8, 12)).initialize(problem, seed=7)
    step.step()
    previous = step.model.leaders[0].target.fitness
    step.inject_solutions([np.zeros(4)], [7])
    assert step.model.leaders[0].target.fitness == 0
    assert step.model.leaders[1].target.fitness == previous


def test_sorted_slots(problem):
    step = MealpyStepAdapter(WOA.HI_WOA(8, 12, feedback_max=2)).initialize(problem, seed=7)
    with step.migration_batch():
        step.inject_solutions([np.zeros(4)], [11])
        step.inject_solutions([np.full(4, 0.1)], [10])
        with pytest.raises(RuntimeError, match="migration"):
            step.step()
        assert step.get_population()[11].fitness == 0
    assert step.get_population()[0].fitness == 0
    assert step.get_population()[1].fitness == pytest.approx(0.04)
    assert step.step()


def test_opposition_initialization(problem):
    result = IslandEnsemble([GWO.OGWO(8, 12), GWO.DevGWO(8, 12)], seed=1, max_evaluations=30).solve(
        problem
    )
    assert result.metadata["partial_initialization"]
    assert result.optimizer_evaluations == {"OGWO": 20, "DevGWO": 10}
    assert len(problem["obj_func"].calls) == 30


def test_no_evolution_is_not_registered():
    # The 3.2.0 DS_GWO class inherits the empty Optimizer.evolve method.
    assert not capabilities(GWO.DS_GWO(8, 12)).stateful
