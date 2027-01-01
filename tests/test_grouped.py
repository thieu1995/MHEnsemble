"""Native subgroups must stay live across migration and partial epochs."""

import mealpy as m
import numpy as np
import pytest
from conftest import registered_model

from mhensemble.adapters import MealpyStepAdapter
from mhensemble.adapters.registry import GROUPED_SEARCHES


def groups(opt):
    if hasattr(opt, "pop_group"):
        return opt.pop_group
    if hasattr(opt, "s_pop"):
        return [opt.s_pop]
    if hasattr(opt, "pop_local"):
        return [opt.pop_local]
    if hasattr(opt, "teams"):
        return [opt.teachers, *opt.teams]
    if hasattr(opt, "pop1"):
        return [opt.pop1, opt.pop2]
    if hasattr(opt, "pop_king"):
        return [opt.pop_tianji, opt.pop_king]
    return opt.groups


@pytest.mark.parametrize("cls", GROUPED_SEARCHES)
@pytest.mark.parametrize("epochs", [0, 1])
def test_grouped_migration(cls, epochs, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=84)
    step.run_steps(epochs)
    opt = step.model
    prior = np.array([a.solution.copy() for g in groups(opt) for a in g])
    step.inject_solutions([np.zeros(4)], [10])
    values = [a for g in groups(opt) for a in g]
    matches = [a for a in values if a.target.fitness == 0]
    if hasattr(opt, "s_pop"):
        assert step.initialization_cost == 36
        np.testing.assert_equal([a.solution for a in values], prior)
    else:
        assert len(matches) == 1
        for name in ("centers", "p_best", "local_leaders"):
            if hasattr(opt, name):
                assert any(a.target.fitness == 0 for a in getattr(opt, name))
    step.evaluator.budget.limit = step.get_nfe() + 3
    before = np.array([a.solution.copy() for a in values])
    assert not step.step() and step.interrupted
    np.testing.assert_equal([a.solution for g in groups(opt) for a in g], before)


def test_grouped_reject_incomplete_teams():
    with pytest.raises(ValueError, match="divisible"):
        MealpyStepAdapter(m.TLO.ImprovedTLO(5, 13, n_teachers=2))
