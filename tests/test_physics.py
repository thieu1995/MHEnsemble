"""Stateful migration in weighted, orbital and annealing models."""

import mealpy as m
import numpy as np
import pytest

from mhensemble.adapters import MealpyStepAdapter


@pytest.mark.parametrize(
    "cls,extra",
    [(m.TWO.OriginalTWO, 0), (m.TWO.LevyTWO, 0), (m.TWO.OppoTWO, 6), (m.TWO.EnhancedTWO, 13)],
)
def test_weights_and_odd_opposition_population(cls, extra, problem):
    step = MealpyStepAdapter(cls(5, 13)).initialize(problem, seed=33)
    assert step.initialization_cost == step.get_nfe() == 13 + extra
    step.inject_solutions([np.zeros(4)], [4])
    weights = np.array([a.weight for a in step.model.pop])
    assert np.all(weights > 0) and weights.argmax() == 4
    assert weights.sum() == pytest.approx(1 + 0.1 * 13)
    assert step.step()


@pytest.mark.parametrize("cls", [m.SA.OriginalSA, m.SA.GaussianSA])
def test_chain_state_and_temperature_survive_transfer(cls, problem):
    step = MealpyStepAdapter(cls(5, 12)).initialize(problem, seed=12)
    assert step.step()
    opt = step.model
    temp = getattr(opt, "temp_current", None)
    point = np.full(4, 1.25)
    step.inject_solutions([point], [1])
    np.testing.assert_array_equal(opt.agent_current.solution, point)
    assert getattr(opt, "temp_current", None) == temp
    assert step.step() and step.get_nfe() == 15


@pytest.mark.parametrize("cls", [m.KOA.OriginalKOA, m.WDO.OriginalWDO])
def test_only_incoming_member_gets_fresh_motion(cls, problem):
    step = MealpyStepAdapter(cls(5, 12)).initialize(problem, seed=74)
    assert step.step()
    opt = step.model
    matrix = opt.velocities if cls is m.KOA.OriginalKOA else opt.dyn_list_velocity
    original = matrix.copy()
    step.inject_solutions([np.zeros(4)], [0])
    np.testing.assert_equal(matrix[1:], original[1:])
    if cls is m.KOA.OriginalKOA:
        assert np.all(matrix[0] == 0) and 0 <= opt.orbital[0] < 1 and opt.period[0] >= 0
    else:
        assert not np.array_equal(matrix[0], original[0])
    assert step.step()
