"""Check per-member memory independently of the best-fitness trajectory."""

import mealpy as m
import numpy as np
import pytest
from conftest import registered_model

from mhensemble.adapters import MealpyStepAdapter


def test_hummingbird_arrival_is_new_food_source(problem):
    step = MealpyStepAdapter(m.AHA.OriginalAHA(6, 12)).initialize(problem, seed=83)
    step.run_steps(2)
    table = step.model.visit_table
    old = table.copy()
    step.inject_solutions([np.zeros(4)], [2])
    peers = np.arange(12) != 2
    assert np.isnan(table[2, 2]) and not np.any(table[2, peers])
    np.testing.assert_array_equal(table[peers, 2], np.nanmax(old[peers], axis=1) + 1)
    np.testing.assert_array_equal(table[peers][:, peers], old[peers][:, peers])


def test_previous_positions_follow_dung_beetles_through_sorting(problem):
    step = MealpyStepAdapter(m.DBO.OriginalDBO(5, 12)).initialize(problem, seed=93)
    step.step()
    opt = step.model
    with step.migration_batch():
        step.inject_solutions([np.zeros(4), np.full(4, 0.001)], [6, 9])
        expected = {id(agent): opt._prev_positions[i].copy() for i, agent in enumerate(opt.pop)}
    for agent, previous in zip(opt.pop, opt._prev_positions, strict=True):
        np.testing.assert_array_equal(previous, expected[id(agent)])
    for i in (0, 1):
        np.testing.assert_array_equal(opt._prev_positions[i], opt.pop[i].solution)


@pytest.mark.parametrize(
    "cls",
    [m.SLO.ImprovedSLO, m.SLO.ModifiedSLO, m.BFO.ABFO, m.ESOA.OriginalESOA, m.BSA.OriginalBSA],
)
def test_personal_memory_reuses_only_measured_arrival(cls, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=5)
    count = step.get_nfe()
    point = np.array([0.1, -0.1, 0.2, 0.5])
    step.inject_solutions([point], [2])
    agent = next(a for a in step.model.pop if np.array_equal(a.solution, point))
    assert step.get_nfe() == count + 1 == len(problem["obj_func"].calls)
    np.testing.assert_array_equal(agent.local_solution, point)
    assert agent.local_target.fitness == point @ point
    assert agent.local_target is not agent.target


@pytest.mark.parametrize(
    "cls,key",
    [
        (m.AHO.OriginalAHO, "stagnation_counter"),
        (m.BA.DevBA, "dyn_list_velocity"),
        (m.DMOA.OriginalDMOA, "C"),
        (m.DMOA.DevDMOA, "C"),
    ],
)
def test_only_recipient_slot_resets(cls, key, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=5)
    step.step()
    values = getattr(step.model, key)
    values[7] = 3
    expected = values.copy()
    expected[7] = 0
    step.inject_solutions([np.zeros(4)], [7])
    np.testing.assert_array_equal(values, expected)
