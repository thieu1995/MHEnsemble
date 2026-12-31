"""Stop midway through the second phase after an internal best update."""

import numpy as np
import pytest
from conftest import Counter, registered_model

from mhensemble.adapters import MealpyStepAdapter
from mhensemble.adapters.registry import MULTIPHASE_SWARMS


@pytest.mark.parametrize("cls", MULTIPHASE_SWARMS)
def test_intermediate_best_updates_are_rolled_back(cls, problem):
    # A decreasing objective makes every observation a strict improvement.
    ticks = iter(range(100))
    problem["obj_func"] = Counter(lambda x: -next(ticks))
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=13, max_evaluations=26)
    opt = step.model
    names = ("list_current_best", "list_global_best", "list_current_worst", "list_global_worst")
    old = {n: getattr(opt.history, n)[-1].solution.copy() for n in names}
    random_state = opt.generator.bit_generator.state
    assert not step.step() and step.interrupted
    assert len(problem["obj_func"].calls) == step.get_nfe() == 26
    assert opt.generator.bit_generator.state == random_state
    for name in names:
        records = getattr(opt.history, name)
        assert len(records) == 1
        np.testing.assert_array_equal(records[-1].solution, old[name])
    assert opt.history.list_global_best[-1].target.fitness == -11
    assert step.finalize().fitness == -25
