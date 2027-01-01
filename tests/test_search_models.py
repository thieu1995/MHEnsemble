"""Measured archives and population-dependent moments."""

import mealpy as m
import numpy as np
import pytest
from conftest import registered_model

from mhensemble.adapters import MealpyStepAdapter


@pytest.mark.parametrize("direction", ["min", "max"])
def test_moments_after_multiple_incoming_edges(problem, direction):
    step = MealpyStepAdapter(m.AEMNA.OriginalAEMNA(7, 12)).initialize(
        dict(problem, minmax=direction), seed=7
    )
    assert step.step()
    opt = step.model
    with step.migration_batch():
        step.inject_solutions([np.full(4, 5.0)], [2])
        step.inject_solutions([np.zeros(4)], [8])
        assert opt.pop[2].target.fitness == 100 and opt.pop[8].target.fitness == 0
    values = [a.target.fitness for a in opt.pop]
    assert values == sorted(values, reverse=direction == "max")
    elite = np.array([a.solution for a in opt.pop[:6]])
    np.testing.assert_allclose(opt.mean, elite.mean(axis=0))
    np.testing.assert_allclose(opt.cov, np.cov(elite.T))
    assert step.step()


@pytest.mark.parametrize(
    "cls",
    [
        m.LaMCTS.OriginalLaMCTS,
        m.ASGA.OriginalASGA,
        m.LEP.OriginalLEP,
        m.GENITOR.OriginalGENITOR,
        m.GL25.OriginalGL25,
    ],
)
def test_record_has_native_fields(cls, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(dict(problem, minmax="max"), seed=33)
    assert step.step()
    opt = step.model
    step.inject_solutions([np.full(4, 5.0)], [1])
    assert opt._record.target.fitness == 100
    if cls is m.LaMCTS.OriginalLaMCTS:
        assert opt.costs[-1] == -100
        np.testing.assert_array_equal(opt.archive[-1], opt.pop[1].solution)
    elif cls is m.ASGA.OriginalASGA:
        assert opt.archive[-1] is opt.pop[1]
    elif cls is m.LEP.OriginalLEP:
        np.testing.assert_array_equal(opt.pop[1].scale, np.full(4, opt.sigma))
    elif cls is m.GENITOR.OriginalGENITOR:
        assert opt.pop[1].cr == opt.cr
    else:
        assert opt.pop[1].uses == 0
    assert step.step()
