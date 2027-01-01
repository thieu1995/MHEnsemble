"""Colony-specific state and evaluation-intensive generations."""

import mealpy as m
import numpy as np
import pytest

from mhensemble.adapters import MealpyStepAdapter


@pytest.mark.parametrize("direction", ["min", "max"])
def test_only_migrating_colony_starts_over(problem, direction):
    problem["minmax"] = direction
    step = MealpyStepAdapter(m.AAA.OriginalAAA(epoch=5, pop_size=12)).initialize(problem, seed=33)
    step.step()
    opt = step.model
    old_sizes = opt.alg_size_matrix.copy()
    old_starvation = opt.starvation.copy()
    step.inject_solutions([np.full(4, 0.125)], [5])
    fitness = np.array([agent.target.fitness for agent in opt.pop])
    old_sizes[5] = opt.calculate_greatness(np.ones(12), fitness, direction)[5]
    old_starvation[5] = 0
    np.testing.assert_array_equal(opt.alg_size_matrix, old_sizes)
    np.testing.assert_array_equal(opt.starvation, old_starvation)
    assert step.step()


@pytest.mark.parametrize(
    "cls",
    [
        m.SMA.OriginalSMA,
        m.SMA.DevSMA,
        m.SBO.DevSBO,
        m.SBO.OriginalSBO,
        m.AAA.OriginalAAA,
        m.WHO.OriginalWHO,
    ],
)
def test_interrupted_native_substeps(cls, problem):
    adapter = MealpyStepAdapter(cls(epoch=6, pop_size=12))
    adapter.initialize(problem, seed=72, max_evaluations=20)
    opt = adapter.model
    attrs = ("sigma", "weights", "alg_size_matrix", "starvation")
    initial = {k: getattr(opt, k).copy() for k in attrs if hasattr(opt, k)}
    assert not adapter.step() and adapter.interrupted
    assert adapter.get_nfe() == len(problem["obj_func"].calls) == 20
    for k in attrs:
        assert hasattr(opt, k) == (k in initial)
        if k in initial:
            np.testing.assert_array_equal(initial[k], getattr(opt, k))
