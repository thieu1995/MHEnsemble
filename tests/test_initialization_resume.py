"""Exercise native initialization under a sequence of partial evaluation budgets."""

import numpy as np
import pytest
from conftest import REAL_CASES, Counter, registered_model
from mealpy import PSO

from mhensemble.adapters import MealpyStepAdapter


@pytest.mark.parametrize("cls", REAL_CASES)
def test_resume_initialization_against_native_streams(cls, problem):
    model = registered_model(cls, 5)
    expected = MealpyStepAdapter(model).initialize(problem, seed=32)
    initial = expected.get_nfe()
    population = [p.solution for p in expected.get_population()]
    expected.run_steps(2)
    trace = problem["obj_func"].calls
    problem["obj_func"] = Counter()
    actual = MealpyStepAdapter(model).initialize(problem, seed=32, max_evaluations=1)
    original = actual.model
    if initial > 1:
        assert actual.interrupted and actual.can_resume
        assert actual.get_population() == []
        assert actual.get_best().fitness == trace[0][1]
        if initial > 2:
            assert not actual.resume(max_evaluations=initial - 1)
            assert actual.get_nfe() == len(problem["obj_func"].calls) == initial - 1
        assert actual.resume(max_evaluations=initial)
    assert actual.epoch == 0 and actual.model is original
    assert actual.get_nfe() == len(problem["obj_func"].calls) == initial
    np.testing.assert_array_equal(population, [p.solution for p in actual.get_population()])
    assert actual.resume(max_evaluations=len(trace) + 1)
    actual.run_steps(1)
    assert expected.epoch == actual.epoch == 2
    assert len(problem["obj_func"].calls) == len(trace) == actual.get_nfe()
    np.testing.assert_array_equal([x for x, _ in problem["obj_func"].calls], [x for x, _ in trace])
    assert actual.model.nfe_counter == expected.model.nfe_counter
    assert (
        actual.model.generator.bit_generator.state == expected.model.generator.bit_generator.state
    )
    assert actual.model.rng.getstate() == expected.model.rng.getstate()
    assert actual.model.history.list_global_best_fit == expected.model.history.list_global_best_fit


def test_resume_copies_repaired_user_starts_and_finalization_discards_prefix(problem):
    starts = np.linspace(-2.0, 2.0, 40).reshape(10, 4)
    prepared = np.round(starts, 1)
    problem["repair"] = lambda x: np.round(x, 1)
    step = MealpyStepAdapter(PSO.OriginalPSO(4, 10)).initialize(
        problem, seed=4, starting_solutions=starts, max_evaluations=3
    )
    starts[:] = 0
    assert step.resume(max_evaluations=12)
    np.testing.assert_array_equal([a.local_solution for a in step.model.pop], prepared)
    assert not step.step() and step.can_resume
    step.finalize()
    assert not step.can_resume
    step.initialize(problem, seed=4, max_evaluations=2)
    best = step.finalize()
    assert best is not None and not step.can_resume
    assert step.get_population() == []
