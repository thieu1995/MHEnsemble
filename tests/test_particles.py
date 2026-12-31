"""Per-particle and per-slot invariants across externally injected PSO restarts."""

import mealpy as m
import numpy as np
import pytest

from mhensemble.adapters import MealpyStepAdapter
from mhensemble.adapters.registry import PARTICLE_SWARMS


@pytest.mark.parametrize("cls", PARTICLE_SWARMS)
def test_personal_memory(cls, problem):
    problem["repair"] = lambda x: np.clip(x, -2.0, 2.0)
    step = MealpyStepAdapter(cls(epoch=8, pop_size=12)).initialize(problem, seed=3)
    opt = step.model
    for a in opt.pop:
        np.testing.assert_equal(a.local_solution, a.solution)
        assert a.local_target.fitness == a.solution @ a.solution
    step.run_steps(2)
    if cls is m.PSO.CL_PSO:
        opt.flags[:] = 3
    elif cls is m.PSO.P_PSO:
        phases = opt.dyn_delta_list.copy()
    incoming = np.array([1.8, -1.8, 1.7, 1.1])
    step.inject_solutions([incoming], [4])
    migrant = opt.pop[4]
    assert migrant.target is not migrant.local_target
    assert migrant.local_target.fitness == incoming @ incoming
    assert not np.shares_memory(migrant.local_solution, migrant.solution)
    np.testing.assert_equal(migrant.local_solution, incoming)
    if cls is m.PSO.QDPSO:
        assert not hasattr(migrant, "velocity")
    else:
        assert np.all(np.isfinite(migrant.velocity))
    if cls is m.PSO.CL_PSO:
        assert opt.flags[4] == 0 and opt.flags[5] == 3
    elif cls is m.PSO.P_PSO:
        assert opt.dyn_delta_list[4] != phases[4]
        np.testing.assert_equal(np.delete(opt.dyn_delta_list, 4), np.delete(phases, 4))
    elif cls is m.PSO.C_PSO:
        assert np.all(opt.dyn_lb <= incoming) and np.all(incoming <= opt.dyn_ub)
    assert step.step()


@pytest.mark.parametrize("cls", PARTICLE_SWARMS)
def test_interrupted_particle_epoch(cls, problem):
    step = MealpyStepAdapter(cls(5, 12)).initialize(
        problem, seed=6, max_evaluations=26 if cls is m.PSO.C_PSO else 17
    )
    opt = step.model
    old = {k: v.copy() for k, v in vars(opt).items() if isinstance(v, np.ndarray)}
    random_state = opt.generator.bit_generator.state
    variable_state = opt.problem.bounds[0].generator.bit_generator.state
    assert not step.step() and step.interrupted
    for k, v in old.items():
        np.testing.assert_equal(getattr(opt, k), v)
    assert random_state == opt.generator.bit_generator.state
    assert variable_state == opt.problem.bounds[0].generator.bit_generator.state
    assert step.get_nfe() == len(problem["obj_func"].calls)
