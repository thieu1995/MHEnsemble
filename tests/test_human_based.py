"""Recipient roles and memory after migration in human-based optimizers."""

import mealpy as m
import numpy as np
import pytest

from mhensemble.adapters import MealpyAdapter, MealpyStepAdapter


@pytest.mark.parametrize("direction", ["min", "max"])
def test_dra_communities_keep_members_and_refresh_representatives(problem, direction):
    problem["minmax"] = direction
    step = MealpyStepAdapter(m.DRA.OriginalDRA(5, 12, n_groups=3)).initialize(problem, seed=19)
    step.step()
    opt = step.model
    groups = opt.group_ids.copy()
    slot = next(i for i in range(12) if i not in opt.missionary_indices)
    point = np.zeros(4) if direction == "min" else np.full(4, 5.0)
    step.inject_solutions([point], [slot])
    np.testing.assert_array_equal(opt.group_ids, groups)
    assert opt.missionary_indices[groups[slot]] == slot
    assert step.step()


def test_warso_new_member_has_no_wins(problem):
    step = MealpyStepAdapter(m.WarSO.OriginalWarSO(5, 12)).initialize(problem, seed=17)
    step.step()
    opt = step.model
    slot = int(np.argmax(opt.wg))
    wins, weights = opt.wg.copy(), opt.wl.copy()
    wins[slot], weights[slot] = 0, 2
    step.inject_solutions([np.zeros(4)], [slot])
    np.testing.assert_array_equal(opt.wg, wins)
    np.testing.assert_array_equal(opt.wl, weights)


@pytest.mark.parametrize("cls", [m.BRO.DevBRO, m.BRO.OriginalBRO])
def test_bro_new_member_has_no_damage(cls, problem):
    step = MealpyStepAdapter(cls(5, 12)).initialize(problem, seed=11)
    step.step()
    step.inject_solutions([np.zeros(4)], [5])
    assert step.model.pop[5].damage == 0


def test_culture_requires_at_least_one_accepted_agent():
    with pytest.raises(ValueError, match="accepted_rate"):
        MealpyAdapter(m.CA.OriginalCA(5, 12, accepted_rate=0.01))
