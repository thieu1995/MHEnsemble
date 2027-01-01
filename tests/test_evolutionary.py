"""Migration semantics for strategies, evolution paths and shrinking populations."""

import mealpy as m
import numpy as np
import pytest

from mhensemble.adapters import MealpyAdapter, MealpyStepAdapter


@pytest.mark.parametrize(
    "cls", [m.ES.OriginalES, m.ES.LevyES, m.EP.OriginalEP, m.EP.LevyEP, m.FEP.OriginalFEP]
)
def test_new_mutation_strategy(cls, problem):
    step = MealpyStepAdapter(cls(epoch=5, pop_size=12)).initialize(problem, seed=71)
    step.step()
    step.inject_solutions([np.zeros(4)], [1])
    agent = next(a for a in step.model.pop if a.target.fitness == 0)
    assert agent.strategy.shape == (4,) and np.all(agent.strategy > 0)
    if cls in (m.EP.OriginalEP, m.EP.LevyEP):
        assert agent.win == 0
    assert step.step()


def test_cma_step_represents_arrival(problem):
    step = MealpyStepAdapter(m.ES.CMA_ES(5, 12)).initialize(problem, seed=16)
    step.step()
    native = step.model
    paths = [x.copy() for x in (native.pc, native.ps, native.C)]
    x = np.arange(4) / 1000
    step.inject_solutions([x])
    arrival = next(a for a in native.pop if np.array_equal(a.solution, x))
    np.testing.assert_allclose(native.x_mean + native.sigma * arrival.step, x, atol=1e-14)
    for actual, expected in zip((native.pc, native.ps, native.C), paths, strict=True):
        np.testing.assert_array_equal(actual, expected)
    offset = step.get_nfe()
    assert step.step()
    assert any(np.allclose(trial, x) for trial, _ in problem["obj_func"].calls[offset:])


def test_shade_migration_uses_live_size_and_preserves_memory(problem):
    step = MealpyStepAdapter(m.SHADE.OriginalL_SHADE(5, 12)).initialize(problem, seed=20)
    assert step.run_steps(3) == 3
    opt = step.model
    size = len(step.get_population())
    assert size == opt.dyn_pop_size < opt.pop_size
    history = opt.dyn_miu_f.copy()
    archive = list(opt.dyn_pop_archive)
    with pytest.raises(ValueError, match="indices"):
        step.inject_solutions([np.zeros(4)], [size])
    step.inject_solutions([np.zeros(4)], [size - 1])
    assert opt.dyn_pop_archive == archive
    np.testing.assert_array_equal(opt.dyn_miu_f, history)
    assert step.run_steps(2) == 2 and len(step.get_population()) == 4


def test_devshade_sampling_range():
    with pytest.raises(ValueError, match="pop_size >= 10"):
        MealpyAdapter(m.SHADE.DevSHADE(3, 8))
