"""Real multitask runs with unequal dimensions and independent reward scales."""

import mealpy as m
import numpy as np
import pytest
from conftest import Counter

from mhensemble import IndependentEnsemble
from mhensemble.adapters import (
    MULTITASK_CLASSES,
    MealpyMultitaskStepAdapter,
    MealpyStepAdapter,
    capabilities,
)


def tasks():
    return [
        dict(
            bounds=m.FloatVar(lb=(-4.0,) * d, ub=(4.0,) * d),
            minmax=direction,
            log_to=None,
            obj_func=Counter(lambda x: x @ x),
        )
        for d, direction in [(3, "min"), (5, "max"), (4, "min")]
    ]


@pytest.mark.parametrize("cls", MULTITASK_CLASSES)
@pytest.mark.parametrize("size", [7, 12])
@pytest.mark.parametrize("explicit_starts", [True, False])
def test_native_mating(cls, size, explicit_starts):
    starts = np.random.default_rng(17).random((3, size, 5)) if explicit_starts else None
    native = cls(epoch=5, pop_size=size)
    reference = tasks()
    best = native.solve(reference, seed=32, mode="single", starting_solutions=starts)
    problems = tasks()
    step = MealpyMultitaskStepAdapter(native).initialize(
        problems, seed=32, starting_solutions=starts
    )
    identity = step.model
    assert step.run_steps(2) == 2 and step.run_steps(8) == 3
    assert step.model is identity and identity is not native
    result = step.finalize()
    assert step.finalize() == result
    assert identity.history.list_global_best_fit == native.history.list_global_best_fit
    assert identity.task_history == native.task_history
    assert identity.generator.bit_generator.state == native.generator.bit_generator.state
    np.testing.assert_array_equal(identity.rmp_matrix, native.rmp_matrix)
    assert (
        step.get_nfe() == native.nfe_counter == identity.nfe_counter == 3 * (size + 5 * (size // 2))
    )
    for i, expected in enumerate(best):
        assert result[i].fitness == expected.target.fitness
        np.testing.assert_array_equal(result[i].solution, expected.solution)
        left = reference[i]["obj_func"].calls
        right = problems[i]["obj_func"].calls
        assert len(left) == len(right) == step.get_nfe(i)
        for (x, y), (z, f) in zip(left, right, strict=True):
            np.testing.assert_array_equal(x, z)
            assert y == f
        for p, a in zip(step.get_population(i), native.subpopulations[i], strict=True):
            np.testing.assert_array_equal(p.solution, a.solution)
            assert p.fitness == a.target.fitness
        np.testing.assert_array_equal(
            step.get_chromosomes(i), [a.chromosome for a in native.subpopulations[i]]
        )


@pytest.mark.parametrize("cls", MULTITASK_CLASSES)
@pytest.mark.parametrize("cap", [5, 17, 25, 39])
def test_partial_task_and_mating_rollback(cls, cap):
    problems = tasks()
    step = MealpyMultitaskStepAdapter(cls(epoch=6, pop_size=8))
    assert step.initialization_cost_for(problems) == 24
    step.initialize(problems, seed=17, max_evaluations=cap)
    if cap > 24:
        if cap > 36:
            assert step.step()
        previous = [step.get_chromosomes(i) for i in range(3)]
        assert not step.step()
        for i, rows in enumerate(previous):
            np.testing.assert_array_equal(rows, step.get_chromosomes(i))
        assert step.model.pop is step.model.subpopulations[0]
        assert len(step.model.task_history) == step.epoch
    else:
        assert all(not step.get_population(i) for i in range(3))
    assert step.interrupted and step.is_terminated()
    assert step.get_nfe() == step.model.nfe_counter == cap
    for i, point in enumerate(step.finalize()):
        calls = problems[i]["obj_func"].calls
        assert step.get_nfe(i) == len(calls)
        if calls:
            assert point.fitness == (max if i == 1 else min)(y for x, y in calls)
        else:
            assert point is None
    step.reset()
    assert step.get_nfe() == 0 and step.is_terminated()


@pytest.mark.parametrize("cls", MULTITASK_CLASSES)
def test_chromosome_transfer_and_new_measurements(cls):
    problems = tasks()
    step = MealpyMultitaskStepAdapter(cls(epoch=4, pop_size=8)).initialize(problems, seed=4)
    assert step.step()
    rows = step.get_chromosomes(0)
    rows[0] = 0.0
    assert not np.array_equal(rows, step.get_chromosomes(0))
    with pytest.raises(ValueError, match="unit"):
        step.inject_chromosomes(0, [[1.1] * 5])
    assert step.inject_chromosomes(1, rows[:1]) == 1
    assert step.get_best(1).fitness == 80 and step.get_nfe(1) == 13
    assert step.inject_chromosomes(0, [[0.5] * 5]) == 1
    assert step.get_best(0).fitness == step.model.g_best.target.fitness == 0
    assert step.run_steps(3) == 3 and step.get_nfe() == 74
    assert step.get_nfe() == sum(len(p["obj_func"].calls) for p in problems)
    step.initialize(tasks(), seed=4, max_evaluations=25)
    assert step.inject_chromosomes(2, [[0.5] * 5, [1.0] * 5]) == 1
    assert step.get_best(2).fitness == 0 and step.interrupted
    with pytest.raises(RuntimeError, match="live"):
        step.inject_chromosomes(2, rows)


def test_single_task_boundary(problem, models):
    native = m.MFEA.OriginalMFEA(5, 8)
    configured = MealpyMultitaskStepAdapter(
        dict(optimizer="MFEA.OriginalMFEA", params={"pop_size": 8})
    )
    assert configured.initialization_cost_for(tasks()) == 24
    support = capabilities(native)
    assert support.multitask_stateful and not support.black_box and not support.stateful
    with pytest.raises(ValueError, match="Multitask"):
        MealpyStepAdapter(native)
    with pytest.raises(ValueError, match="Multitask"):
        IndependentEnsemble([native]).solve(problem)
    with pytest.raises(ValueError, match="at least two"):
        MealpyMultitaskStepAdapter(native).initialize([problem])
    with pytest.raises(ValueError, match="MFEA"):
        MealpyMultitaskStepAdapter(models[0])
    assert not problem["obj_func"].calls
