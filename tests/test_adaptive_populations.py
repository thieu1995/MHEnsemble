"""Changing population sizes, two-pool DE and native agent encodings."""

import mealpy as m
import numpy as np
import pytest
from conftest import registered_model

from mhensemble.adapters import MealpyStepAdapter


def test_reuse_after_native_resize(problem):
    opt = m.DE.SAP_DE(4, 12)
    opt.solve(problem, seed=32)
    solved_size = len(opt.pop)
    step = MealpyStepAdapter(opt)
    assert step.initialization_cost == opt.fixed_pop_size == 12
    step.initialize(problem, seed=32)
    assert step.get_nfe() == 12
    assert step.run_steps(4) == 4
    assert len(step.model.pop) == solved_size == len(opt.pop)


def test_de_big_and_small_pools(problem):
    step = MealpyStepAdapter(m.J2020.OriginalJ2020(6, 20)).initialize(problem, seed=41)
    assert step.step()
    opt = step.model
    slots = [0, opt.big_size]
    step.inject_solutions([np.zeros(4), np.ones(4)], slots)
    for i in slots:
        assert opt.pop[i].f == 0.5 and opt.pop[i].cr == 0.9
    assert step.step() and len(opt.pop) == opt.small_size + opt.big_size


def test_memetic_migrant_keeps_exact_measured_phenotype(problem):
    step = MealpyStepAdapter(registered_model(m.MA.OriginalMA)).initialize(problem, seed=27)
    x = np.array([-5.0, 0.0, 1.75, 5.0])
    step.inject_solutions([x], [2])
    opt = step.model
    a = next(a for a in opt.pop if np.array_equal(a.solution, x))
    np.testing.assert_array_equal(a.solution, x)
    assert a.target.fitness == x @ x
    quantized = opt.decode__(a.bitstring)
    assert np.all(np.abs(quantized - x) <= 5 / (2**opt.bits_per_param - 1))
    assert not np.array_equal(quantized, x)
    assert step.step()


@pytest.mark.parametrize(
    "cls",
    [
        m.EnMODE.OriginalEnMODE,
        m.COLSHADE.OriginalCOLSHADE,
        m.EsCMAgES.OriginalEsCMAgES,
        m.FROFI.OriginalFROFI,
    ],
)
def test_unconstrained_native_agents(cls, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=9)
    assert step.step()
    step.inject_solutions([np.zeros(4)], [0])
    assert step.model.pop[0].violation == 0
    if cls is m.EsCMAgES.OriginalEsCMAgES:
        assert step.model._local_best.target.fitness == 0
        assert not step.model.mean.any() and step.model.age == 0
    assert step.step()
