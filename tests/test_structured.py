"""Validate migration into native hierarchies and special initializers."""

import mealpy as m
import numpy as np
import pytest
from conftest import registered_model

from mhensemble.adapters import MealpyStepAdapter, capabilities
from mhensemble.adapters.registry import STRUCTURED_POPULATIONS


@pytest.mark.parametrize("cls", STRUCTURED_POPULATIONS)
@pytest.mark.parametrize("epochs", [0, 2])
def test_structured_arrival(cls, epochs, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=16)
    step.run_steps(epochs)
    opt = step.model
    slot = len(opt.pop) - 1
    if hasattr(opt, "occupied_list"):
        slot = int(np.argmin(opt.occupied_list))
    before = step.get_nfe()
    step.inject_solutions([np.zeros(4)], [slot])
    assert step.get_nfe() == before + 1
    if cls is m.WCA.OriginalWCA:
        assert any(a.target.fitness == 0 for g in [opt.pop_best, *opt.streams.values()] for a in g)
    elif cls is m.ICA.OriginalICA:
        assert any(
            a.target.fitness == 0 for g in [opt.pop_empires, *opt.empires.values()] for a in g
        )
    elif cls is m.SSpiderO.OriginalSSpiderO:
        assert any(a.target.fitness == 0 for a in opt.pop_females + opt.pop_males)
    elif cls is m.TPO.DevTPO:
        assert any(a.target.fitness == 0 for a in opt.pop_total[slot])
    elif cls is m.CLCO.OriginalCLCO:
        assert opt.center.target.fitness == 0
    elif cls is m.DO.OriginalDO:
        assert opt.pop_delta[slot].target.fitness == 0
    elif cls is m.HCO.OriginalHCO:
        assert opt.pop_p[slot].target.fitness == 0
    elif hasattr(opt, "occupied_list"):
        assert opt.occupied_list[slot] and slot in opt.occupied_idx_list
    else:
        assert len(opt.pop) == 2 * opt.pop_size and opt.dyn_USN[0] == 0
    assert step.step()


@pytest.mark.parametrize("cls", [m.TPO.DevTPO, m.CLCO.OriginalCLCO])
def test_structured_native_initialization_only(cls, problem):
    model = registered_model(cls)
    assert capabilities(model).stateful and not capabilities(model).restart_transfer
    step = MealpyStepAdapter(model)
    with pytest.raises(ValueError, match="native initialization"):
        step.initialize(problem, seed=2, starting_solutions=np.zeros((12, 4)))
    assert not problem["obj_func"].calls
    step.initialize(problem, seed=2, max_evaluations=step.initialization_cost - 1)
    assert step.interrupted and not step.get_population()
    assert step.finalize().fitness == min(y for _, y in problem["obj_func"].calls)
