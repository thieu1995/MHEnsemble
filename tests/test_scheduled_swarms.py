"""Swarms with degenerate or varying native evaluation schedules."""

import mealpy as m
import numpy as np
import pytest
from conftest import Counter

from mhensemble import IslandEnsemble
from mhensemble.adapters import MealpyStepAdapter


def test_no_trial_epoch_on_a_flat_landscape(problem):
    problem["obj_func"] = Counter(lambda x: 2.0)
    ensemble = IslandEnsemble(
        [m.EPC.DevEPC(4, 12), m.EPC.DevEPC(4, 12)],
        max_evaluations=200,
        migration_interval=1,
        seed=20,
    )
    result = ensemble.solve(problem)
    assert result.nfe == len(problem["obj_func"].calls) == 24
    assert result.fitness == 2.0 and result.migration_history
    assert all(entry["used"] == 0 for entry in result.allocation_history if entry["kind"] == "step")


def test_orca_live_size_and_radius(problem):
    step = MealpyStepAdapter(m.ORCA.OriginalOrcaOA(5, 12)).initialize(problem, seed=3)
    assert step.step() and len(step.get_population()) == 11
    radius = step.model.R
    step.inject_solutions([np.zeros(4)])
    assert step.model.R == radius
    assert step.step() and step.model.R < radius


def test_invalid_sampling_intervals_rejected():
    with pytest.raises(ValueError, match="p_percent"):
        MealpyStepAdapter(m.ORCA.OriginalOrcaOA(4, 8))
    with pytest.raises(ValueError, match="n_food_sources"):
        MealpyStepAdapter(m.SquirrelSA.OriginalSquirrelSA(4, 6, n_food_sources=4))


def test_wso_velocity_survives_on_unchanged_slots(problem):
    step = MealpyStepAdapter(m.WSO.OriginalWSO(5, 12)).initialize(problem, seed=24)
    step.step()
    prior = step.model.v.copy()
    step.inject_solutions([np.zeros(4)], [8])
    prior[8] = 0
    np.testing.assert_equal(prior, step.model.v)
