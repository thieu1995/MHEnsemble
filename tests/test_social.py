"""Auxiliary populations and recipient-dependent caches."""

import mealpy as m
import numpy as np
import pytest
from conftest import registered_model

from mhensemble.adapters import MealpyAdapter, MealpyStepAdapter, capabilities


def test_election_size_and_new_leaders(problem):
    model = m.PO.OriginalPO(epoch=7, pop_size=6)
    spec = MealpyAdapter(model).configuration()
    assert spec["params"]["pop_size"] == 6
    step = MealpyStepAdapter(spec).initialize(problem, seed=7)
    assert step.get_nfe() == 36 and step.step()
    step.inject_solutions([np.zeros(4)], [14])
    opt = step.model
    assert opt.pop_prev[14].target.fitness == 0
    assert opt.leaders_idx[2] == opt.winners_idx[2] == 14
    assert step.step()


@pytest.mark.parametrize(
    "cls",
    [
        m.ILA.OriginalILA,
        m.HBO.OriginalHBO,
        m.CO.OriginalCO,
        m.ChameleonSA.IChameleonSA,
        m.ChameleonSA.OriginalChameleonSA,
        m.GRSA.OriginalGRSA,
        m.GCO.OriginalGCO,
        m.GCO.DevGCO,
        m.CDDO.OriginalCDDO,
        m.AFT.OriginalAFT,
    ],
)
def test_recipient_memories(cls, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=9)
    assert step.step()
    step.inject_solutions([np.zeros(4)], [4])
    opt = step.model
    if cls is m.ILA.OriginalILA:
        assert (
            opt.pop_prev[4].target.fitness == opt.fitness[4] == opt.current_best.target.fitness == 0
        )
        assert not opt.experts[4].any()
    elif cls is m.HBO.OriginalHBO:
        assert all(t.fitness == opt.pop[i].target.fitness for t, i in opt.heap)
    elif cls is m.CO.OriginalCO:
        assert opt.prey.target.fitness == opt.home[4].target.fitness == 0
    elif cls in (m.ChameleonSA.OriginalChameleonSA, m.ChameleonSA.IChameleonSA):
        assert opt.pop_personal[4].target.fitness == 0
        assert not (opt.V if hasattr(opt, "V") else opt.velocities)[4].any()
    elif cls is m.GRSA.OriginalGRSA:
        assert not opt.prev_pop[4].any() and opt.geodesic_f[4] == 0
    elif cls is m.CDDO.OriginalCDDO:
        assert opt.pop_local[4].target.fitness == opt.list_gr[4] == 0
    elif cls is m.AFT.OriginalAFT:
        assert opt.pop_best[4].target.fitness == 0
    else:
        assert opt.dyn_list_life_signal[4] == 70 and opt.dyn_list_cell_counter[4] == 1
    assert step.step()


def test_native_grid_and_tabu(problem):
    assert not capabilities(m.PSS.OriginalPSS()).restart_transfer
    step = MealpyStepAdapter(m.TS.OriginalTS(5, 12)).initialize(problem, seed=5)
    assert step.step()
    step.inject_solutions([np.ones(4)], [1])
    assert tuple(step.model.x) == step.model.tabu_list[1] == (1.0,) * 4
