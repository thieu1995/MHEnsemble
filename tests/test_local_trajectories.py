"""A move to a new point must not reuse a stale differential estimate."""

import mealpy as m
import numpy as np
import pytest
from conftest import registered_model

from mhensemble.adapters import MealpyStepAdapter


@pytest.mark.parametrize(
    "cls",
    [
        m.Adam.OriginalAdam,
        m.RMSProp.OriginalRMSProp,
        m.FRCG.OriginalFRCG,
        m.BFGS.OriginalBFGS,
        m.SQP.OriginalSQP,
        m.SRS.OriginalSRS,
    ],
)
def test_local_memory_after_move(cls, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=3)
    assert step.run_steps(2) == 2
    step.inject_solutions([np.ones(4)])
    opt = step.model
    assert step.epoch == 2 and len(opt.pop) == 1
    if cls is m.BFGS.OriginalBFGS:
        assert opt.previous_x is opt.previous_gradient is None
        np.testing.assert_array_equal(opt.hessian, np.eye(4))
    elif cls is m.SQP.OriginalSQP:
        assert opt.pop[0].violation == 0 and not opt.pop[0].residuals.size
        np.testing.assert_array_equal(opt.hessian, np.eye(4))
    elif cls is m.FRCG.OriginalFRCG:
        assert not opt.previous_direction.any() and opt.previous_squared == 0
    elif cls is m.SRS.OriginalSRS:
        np.testing.assert_array_equal(opt.center, np.ones(4))
    else:
        assert not opt.v.any()
        if cls is m.Adam.OriginalAdam:
            assert not opt.m.any()
    assert step.step()


def test_gradient_calls_and_iteration_rollback(problem):
    step = MealpyStepAdapter(m.BFGS.OriginalBFGS(epoch=5)).initialize(
        problem, seed=7, max_evaluations=10
    )
    before = step.get_member(0)
    assert not step.step() and step.interrupted
    assert step.model.previous_x is None and not hasattr(step.model, "previous_gradient")
    assert step.get_member(0).fitness == before.fitness
    assert step.get_nfe() == len(problem["obj_func"].calls) == 10


def test_reject_unranked_constraints(problem):
    step = MealpyStepAdapter(m.SQP.OriginalSQP(epoch=3))
    with pytest.raises(ValueError, match="scalar fitness"):
        step.initialize(dict(problem, constraints=lambda x: x - 1), seed=7)
    assert not problem["obj_func"].calls
