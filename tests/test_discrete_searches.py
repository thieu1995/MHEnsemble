"""Equivalence and actual transfers on discrete native representations."""

import mealpy as m
import numpy as np
import pytest
from conftest import Counter, registered_model

from mhensemble import IndependentEnsemble, IslandEnsemble
from mhensemble.adapters import MealpyAdapter, MealpyStepAdapter
from mhensemble.adapters.registry import DISCRETE_SEARCHES


def instance(cls, direction="min"):
    if cls is m.ACO.OriginalACO:
        bounds = m.PermutationVar(valid_set=tuple(range(10)))
        matrix = np.abs(np.subtract.outer(np.arange(10), np.arange(10)))
        objective = Counter(lambda x: matrix[x, np.roll(x, -1)].sum())
    else:
        bounds = m.BinaryVar(n_vars=10)
        objective = Counter(lambda x: x @ np.arange(1, 11))
    return dict(bounds=bounds, obj_func=objective, minmax=direction, log_to=None)


@pytest.mark.parametrize("cls", DISCRETE_SEARCHES)
@pytest.mark.parametrize("direction", ["min", "max"])
def test_native_discrete_equivalence(cls, direction):
    native = registered_model(cls)
    p = instance(cls, direction)
    expected = native.solve(p, seed=32, mode="single")
    q = instance(cls, direction)
    step = MealpyStepAdapter(native).initialize(q, seed=32)
    assert step.run_steps(2) == 2 and step.run_steps(5) == 3
    actual = step.finalize()
    np.testing.assert_array_equal(actual.solution, expected.solution)
    assert actual.fitness == expected.target.fitness
    assert native.history.list_global_best_fit == step.model.history.list_global_best_fit
    assert native.history.list_diversity == step.model.history.list_diversity
    assert native.generator.bit_generator.state == step.model.generator.bit_generator.state
    assert native.rng.getstate() == step.model.rng.getstate()
    assert (
        step.get_nfe() == len(p["obj_func"].calls) == len(q["obj_func"].calls) == native.nfe_counter
    )
    for (x, y), (z, f) in zip(p["obj_func"].calls, q["obj_func"].calls, strict=True):
        np.testing.assert_array_equal(x, z)
        assert y == f
    for a, b in zip(native.pop, step.model.pop, strict=True):
        np.testing.assert_array_equal(a.solution, b.solution)
        assert a.target.fitness == b.target.fitness == p["obj_func"].fn(b.solution)
    if cls is m.ACO.OriginalACO:
        np.testing.assert_array_equal(native.pheromone, step.model.pheromone)
    else:
        assert native.visited == step.model.visited
        np.testing.assert_array_equal(native.best_bits, step.model.best_bits)
        assert native.best_depth == step.model.best_depth


@pytest.mark.parametrize("cls", DISCRETE_SEARCHES)
def test_migrant_updates_native_memory(cls):
    p = instance(cls)
    step = MealpyStepAdapter(registered_model(cls)).initialize(p, seed=15)
    assert step.step()
    ev = step.evaluator
    opt = step.model
    before = step.get_nfe()
    with pytest.raises(ValueError, match="encoded"):
        step.inject_solutions([np.full(10, 0.5)])
    if cls is m.ACO.OriginalACO:
        x = np.arange(10)
        old = opt.pheromone.copy()
    else:
        x = np.zeros(10)
    ev.evaluate("sender", x)
    migrant = ev.last["sender"]
    assert step.inject_solutions([migrant], [2]) == 1
    assert step.get_member(2).source == "sender"
    assert step.get_nfe() == before == len(p["obj_func"].calls) - 1
    if cls is m.ACO.OriginalACO:
        assert np.count_nonzero(old < opt.pheromone) == 10
    else:
        assert np.packbits(x.astype(np.uint8)).tobytes() in opt.visited
        node = opt.tree
        while node.children is not None:
            node = node.children[0]
        np.testing.assert_array_equal(node.bits, x)
        np.testing.assert_array_equal(opt.best_bits, x)
    step.inject_solutions([migrant], [3], reevaluate=True)
    assert step.get_nfe() == before + 1
    assert step.run_steps(3) == 3


@pytest.mark.parametrize("cls", DISCRETE_SEARCHES)
def test_starts_interrupt_and_restore(cls, problem):
    opt = registered_model(cls)
    with pytest.raises(ValueError, match="Var"):
        MealpyStepAdapter(opt).initialize(problem, seed=10)
    p = instance(cls)
    starts = np.array([x for x, _ in _initial_points(cls)])
    box = MealpyAdapter(opt)
    box.solve(p, max_evaluations=14, seed=10, starting_solutions=starts)
    calls = p["obj_func"].calls
    assert box.nfe == len(calls) == 14
    np.testing.assert_array_equal([x for x, y in calls[:12]], starts)
    assert box.population and all(
        any(np.array_equal(z, x) and f == y for x, y in calls) for z, f in box.population
    )
    q = instance(cls)
    step = MealpyStepAdapter(opt).initialize(
        q, seed=10, starting_solutions=starts, max_evaluations=13
    )
    previous = step.get_population()
    assert not step.step() and step.interrupted and step.get_nfe() == len(q["obj_func"].calls) == 13
    np.testing.assert_array_equal(
        [p.solution for p in previous], [p.solution for p in step.get_population()]
    )
    if cls is m.BSPGA.OriginalBSPGA:
        assert len(step.model.visited) == 12
    assert step.finalize().fitness == min(y for _, y in q["obj_func"].calls)


def _initial_points(cls):
    p = instance(cls)
    MealpyStepAdapter(registered_model(cls)).initialize(p, seed=71)
    return p["obj_func"].calls[:12]


@pytest.mark.parametrize("cls", DISCRETE_SEARCHES)
@pytest.mark.parametrize("mode", ["stateful", "restart", "threaded"])
def test_exchange_and_parallel_discrete(cls, mode):
    p = instance(cls)
    models = [registered_model(cls, 12), registered_model(cls, 12)]
    if mode == "threaded":
        model = IndependentEnsemble(models, n_jobs=2, max_evaluations=95, seed=17)
    else:
        model = IslandEnsemble(
            models,
            migration_interval=1,
            migration_size=2,
            replacement="worst",
            execution_mode=mode,
            max_evaluations=95,
            seed=17,
        )
    result = model.solve(p)
    calls = p["obj_func"].calls
    assert result.nfe == len(calls) == 95
    assert result.fitness == p["obj_func"].fn(result.solution) == min(y for _, y in calls)
    if mode != "threaded":
        assert len({e["source"] for e in result.migration_history if e["accepted"]}) == 2


@pytest.mark.parametrize("cls", DISCRETE_SEARCHES)
@pytest.mark.parametrize("during_initialization", [False, True])
def test_resume_discrete_epoch(cls, during_initialization):
    model = registered_model(cls)
    p = instance(cls)
    direct = MealpyStepAdapter(model).initialize(p, seed=32)
    cap = 1 if during_initialization else direct.get_nfe() + 1
    direct.run_steps(5)
    q = instance(cls)
    resumed = MealpyStepAdapter(model).initialize(q, seed=32, max_evaluations=cap)
    resumed.run_steps(5)
    assert resumed.can_resume
    resumed.resume(max_evaluations=direct.get_nfe() + 1)
    resumed.run_steps(5)
    assert resumed.get_nfe() == direct.get_nfe()
    for (x, y), (z, f) in zip(p["obj_func"].calls, q["obj_func"].calls, strict=True):
        np.testing.assert_array_equal(x, z)
        assert y == f
