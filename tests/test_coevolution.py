"""Verify subpopulation aliases and transfers before and after grouping."""

import mealpy as m
import numpy as np
import pytest
from conftest import registered_model

from mhensemble.adapters import MealpyStepAdapter


@pytest.mark.parametrize("cls", [m.COCMA.OriginalCOCMA, m.HCC.OriginalHCC])
def test_late_interrupt_restores_cma_blocks(cls, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=7)
    assert step.step()
    model = step.model
    step.inject_solutions([np.zeros(4)], [2])
    assert len(model.blocks) == 2
    for _, block in model.blocks:
        np.testing.assert_array_equal(block.mean, [0, 0])
        assert block.age == 1
    if cls is m.HCC.OriginalHCC:
        assert model.upper[2] is model.pop[2]
    before = [b.cov.copy() for _, b in model.blocks]
    step.evaluator.budget.limit = step.get_nfe() + (25 if cls is m.HCC.OriginalHCC else 13)
    assert not step.step() and step.interrupted
    for (_, block), cov in zip(model.blocks, before, strict=True):
        assert block.age == 1
        np.testing.assert_array_equal(block.cov, cov)
    if cls is m.HCC.OriginalHCC:
        assert model.upper[2] is model.pop[2]


@pytest.mark.parametrize("cls", [m.CCPSO2.OriginalCCPSO2, m.CPSO.OriginalCPSO])
def test_component_costs_must_be_remeasured(cls, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=7)
    step.inject_solutions([np.ones(4)], [3])
    opt = step.model
    np.testing.assert_array_equal(opt.positions[3], np.ones(4))
    assert step.step()
    step.inject_solutions([np.zeros(4)], [3])
    np.testing.assert_array_equal(opt.personal[3], np.zeros(4))
    assert np.isinf(opt.costs[:, 3] if cls is m.CCPSO2.OriginalCCPSO2 else opt.costs[3]).all()
    assert step.step()
    assert np.isfinite(opt.costs).all()


def test_incremental_particle_memory(problem):
    step = MealpyStepAdapter(m.IPSO.OriginalIPSO(epoch=6, capacity=4)).initialize(problem, seed=6)
    step.run_steps(3)
    step.inject_solutions([np.zeros(4)], [3])
    assert step.model.personal[3] is step.model.pop[3]
    np.testing.assert_array_equal(step.model.velocity[3], np.zeros(4))
    assert step.run_steps(3) == 3 and len(step.model.pop) == 4
