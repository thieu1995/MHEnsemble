"""Resume a measured epoch prefix without calling the objective twice."""

import numpy as np
import pytest
from conftest import REAL_CASES, Counter, registered_model
from mealpy import DE, PSO

from mhensemble import EvaluationBudget, ObjectiveEvaluator
from mhensemble.adapters import MealpyStepAdapter


@pytest.mark.parametrize("cls", REAL_CASES)
def test_resume_first_boundary_against_uninterrupted(cls, problem):
    model = registered_model(cls, 5)
    expected = MealpyStepAdapter(model).initialize(problem, seed=32)
    initial = expected.get_nfe()
    expected.run_steps(5)
    calls = problem["obj_func"].calls
    problem["obj_func"] = Counter()
    actual = MealpyStepAdapter(model).initialize(problem, seed=32, max_evaluations=initial + 1)
    identity = actual.model
    actual.run_steps(5)
    if actual.epoch < 5:
        assert actual.can_resume
        assert actual.resume(max_evaluations=len(calls) + 1)
        actual.run_steps(5)
    assert actual.model is identity
    assert actual.epoch == expected.epoch == 5
    assert len(problem["obj_func"].calls) == actual.get_nfe() == len(calls)
    np.testing.assert_array_equal([x for x, _ in problem["obj_func"].calls], [x for x, _ in calls])
    assert actual.model.nfe_counter == expected.model.nfe_counter
    assert actual.model.history.list_global_best_fit == expected.model.history.list_global_best_fit
    assert (
        actual.model.generator.bit_generator.state == expected.model.generator.bit_generator.state
    )
    assert actual.model.rng.getstate() == expected.model.rng.getstate()
    np.testing.assert_array_equal(
        [p.solution for p in actual.get_population()],
        [p.solution for p in expected.get_population()],
    )


@pytest.mark.parametrize("cls", [PSO.OriginalPSO, DE.OriginalDE])
def test_multiple_stops_preserve_repaired_proposals_and_ledger(cls, problem):
    problem.update(minmax="max", repair=lambda x: np.round(x, 2))
    step = MealpyStepAdapter(cls(6, 12)).initialize(
        problem, seed=9, max_evaluations=27, save_population=True
    )
    assert step.run_steps(5) == 1 and step.interrupted
    assert step.get_nfe() == 27
    for cap in [28, 31, 34]:
        assert not step.resume(max_evaluations=cap)
        assert step.epoch == 1 and len(problem["obj_func"].calls) == step.get_nfe() == cap
    assert step.resume(max_evaluations=100)
    step.run_steps(6)
    trace = problem["obj_func"].calls
    assert len(trace) == len(step.evaluator.history.global_best)
    assert len(step.model.history.list_population) == 6
    problem["obj_func"] = Counter()
    direct = MealpyStepAdapter(cls(6, 12)).initialize(problem, seed=9)
    direct.run_steps(6)
    np.testing.assert_array_equal([x for x, _ in trace], [x for x, _ in problem["obj_func"].calls])
    assert step.get_best().fitness == direct.get_best().fitness


def test_resume_conditions_and_finalization(problem):
    step = MealpyStepAdapter(PSO.OriginalPSO(3, 10))
    assert not step.can_resume
    step.initialize(problem, seed=1, max_evaluations=7)
    assert step.interrupted and step.can_resume
    assert step.resume(max_evaluations=10)
    assert step.epoch == 0 and len(step.get_population()) == 10
    step.initialize(problem, seed=1, max_evaluations=20)
    assert step.step() and step.can_resume
    with pytest.raises(ValueError, match="larger"):
        step.resume(max_evaluations=20)
    assert step.can_resume and step.resume(max_evaluations=30)
    step.finalize()
    with pytest.raises(RuntimeError, match="standalone"):
        step.resume(max_evaluations=40)
    ledger = ObjectiveEvaluator(problem, EvaluationBudget(12))
    step.initialize(evaluator=ledger, seed=1)
    assert not step.step() and not step.can_resume


def test_fail_closed_if_random_stream_changes(problem):
    step = MealpyStepAdapter(DE.OriginalDE(5, 12)).initialize(problem, seed=4, max_evaluations=14)
    assert not step.step()
    step.model.generator.random(7)
    with pytest.raises(RuntimeError, match="diverged"):
        step.resume(max_evaluations=40)
    assert len(problem["obj_func"].calls) == step.get_nfe() == 14
    assert step.is_terminated()


def test_resume_after_particle_transfer(problem):
    def run(cap):
        step = MealpyStepAdapter(PSO.OriginalPSO(5, 12)).initialize(
            problem, seed=27, max_evaluations=cap
        )
        step.step()
        step.inject_solutions([np.zeros(4)], [4])
        step.run_steps(4)
        return step

    expected = run(100)
    calls = problem["obj_func"].calls
    problem["obj_func"] = Counter()
    step = run(29)
    assert step.interrupted and step.resume(max_evaluations=100)
    step.run_steps(4)
    assert len(calls) == step.get_nfe()
    np.testing.assert_array_equal([x for x, _ in calls], [x for x, _ in problem["obj_func"].calls])
    for a, b in zip(expected.model.pop, step.model.pop, strict=True):
        np.testing.assert_array_equal(a.velocity, b.velocity)
        np.testing.assert_array_equal(a.local_solution, b.local_solution)
