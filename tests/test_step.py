import mealpy as m
import numpy as np
import pytest
from conftest import Counter, registered_model

from mhensemble.adapters import STATEFUL_CLASSES, MealpyStepAdapter, capabilities
from mhensemble.core import EvaluationBudget, ObjectiveEvaluator


@pytest.mark.parametrize("cls", STATEFUL_CLASSES)
@pytest.mark.parametrize("direction", ["min", "max"])
def test_native_equivalence(cls, problem, direction):
    problem["minmax"] = direction
    native = registered_model(cls, 5)
    expected = native.solve(problem, mode="single", seed=32)
    reference = problem["obj_func"].calls
    calls = len(reference)
    problem["obj_func"] = Counter()
    step = MealpyStepAdapter(native).initialize(problem, seed=32)
    identity = step.model
    assert step.run_steps(2) == 2 and step.run_steps(5) == 3
    actual = step.finalize()
    assert step.model is identity and step.is_terminated()
    assert actual.fitness == expected.target.fitness
    np.testing.assert_array_equal(actual.solution, expected.solution)
    assert len(problem["obj_func"].calls) == step.get_nfe() == calls
    # Equal best values alone could hide different proposals or random streams.
    trials = problem["obj_func"].calls
    np.testing.assert_array_equal([x for x, _ in reference], [x for x, _ in trials])
    np.testing.assert_array_equal([y for _, y in reference], [y for _, y in trials])
    assert native.nfe_counter == identity.nfe_counter
    assert native.history.list_global_best_fit == identity.history.list_global_best_fit
    assert native.history.list_diversity == identity.history.list_diversity
    for a, b in zip(native.pop, identity.pop, strict=True):
        np.testing.assert_array_equal(a.solution, b.solution)
        assert a.target.fitness == b.target.fitness
        assert b.target.fitness == pytest.approx(b.solution @ b.solution)
        for key in (
            "age",
            "velocity",
            "strategy",
            "win",
            "step",
            "damage",
            "mass",
            "den",
            "vol",
            "acc",
            "weight",
            "loudness",
            "pulse_rate",
            "pulse_frequency",
            "flag",
            "nutrients",
            "hunger",
            "mask",
            "g",
            "m",
            "v",
            "intensity",
        ):
            if hasattr(a, key):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        if hasattr(a, "local_solution"):
            np.testing.assert_array_equal(a.local_solution, b.local_solution)
        if hasattr(a, "q_table"):
            np.testing.assert_array_equal(a.q_table.table, b.q_table.table)
        if hasattr(a, "local_target"):
            assert a.local_target.fitness == b.local_target.fitness
    for attr in [
        "starvation",
        "alg_size_matrix",
        "weights",
        "dyn_beta",
        "trials",
        "dyn_radius",
        "mint",
        "prey_energy",
        "R",
        "heat_radiation",
        "current_mutation_factor",
        "v",
        "visit_table",
        "stagnation_counter",
        "_prev_positions",
        "tau",
        "pti",
        "polarization",
        "SIF",
        "sigma_temp",
        "dyn_list_velocity",
        "velocities",
        "orbital",
        "period",
        "RI",
        "dyn_t",
        "dyn_sigma",
        "temp_current",
        "means",
        "stdevs",
        "dyn_fw",
        "wl",
        "wg",
        "group_ids",
        "missionary_indices",
        "dyn_delta",
        "dyn_pop_size",
        "noise",
        "ps",
        "pc",
        "sigma",
        "C",
        "x_mean",
        "dyn_list_cr",
        "dyn_miu_f",
        "dyn_miu_cr",
        "k_counter",
        "v_max",
        "dyn_delta_list",
        "flags",
        "dyn_lb",
        "dyn_ub",
    ]:
        if hasattr(native, attr):
            np.testing.assert_array_equal(getattr(native, attr), getattr(identity, attr))
    if hasattr(native, "dyn_pop_archive"):
        for a, b in zip(native.dyn_pop_archive, identity.dyn_pop_archive, strict=True):
            np.testing.assert_array_equal(a.solution, b.solution)
            assert a.target.fitness == b.target.fitness
    assert native.generator.bit_generator.state == identity.generator.bit_generator.state
    assert native.rng.getstate() == identity.rng.getstate()
    assert step.finalize().fitness == actual.fitness
    step.reset()
    assert not step.get_population() and step.get_nfe() == 0


@pytest.mark.parametrize("cls", STATEFUL_CLASSES)
def test_injection(cls, problem):
    ev = ObjectiveEvaluator(problem, EvaluationBudget(4000))
    step = MealpyStepAdapter(registered_model(cls, 4)).initialize(evaluator=ev, seed=15)
    step.step()
    ev.evaluate("sender", np.zeros(4))
    before = step.get_nfe()
    assert step.inject_solutions([ev.last["sender"]], [0]) == 1
    assert step.get_nfe() == before
    assert step.get_best().fitness == 0
    assert step.get_population()[0].source == "sender"
    agent = step.model.pop[0]
    if cls is m.PSO.OriginalPSO:
        assert agent.velocity.shape == (4,) and agent.local_target.fitness == 0
        np.testing.assert_array_equal(agent.local_solution, np.zeros(4))
    elif cls is m.ABC.OriginalABC:
        assert step.model.trials[0] == 0
    step.inject_solutions([np.ones(4)])
    assert step.get_nfe() == before + 1
    assert step.run_steps(3) == 3


def test_capability(problem):
    class UnregisteredPSO(m.PSO.OriginalPSO):
        """Even inheriting from a registered class needs an explicit audit."""

    other = UnregisteredPSO(3, 12)
    assert not capabilities(other).stateful
    with pytest.raises(ValueError, match="restart"):
        MealpyStepAdapter(other)


def test_partial(problem):
    adapter = MealpyStepAdapter(m.PSO.OriginalPSO(4, 10))
    adapter.initialize(problem, seed=10, max_evaluations=13)
    before = adapter.get_population()
    assert not adapter.step() and adapter.get_nfe() == 13
    assert [p.fitness for p in adapter.get_population()] == [p.fitness for p in before]
    assert adapter.finalize().fitness == min(y for x, y in problem["obj_func"].calls)


def test_documented_registry():
    from pathlib import Path

    guide = (Path(__file__).resolve().parents[1] / "docs" / "compatibility.rst").read_text()
    assert len(set(STATEFUL_CLASSES)) == len(STATEFUL_CLASSES)
    for cls in STATEFUL_CLASSES:
        assert f"{cls.__module__.split('.')[-1]}.{cls.__name__}" in guide
        assert capabilities(registered_model(cls, 5)).state_preserving_migration


@pytest.mark.parametrize("cls", STATEFUL_CLASSES)
def test_partial_generation_restores_population(cls, problem):
    adapter = MealpyStepAdapter(registered_model(cls))
    initial = adapter.initialization_cost_for(problem)
    if cls in (m.HCO.OriginalHCO, m.GPSO.OriginalGPSO, m.SACCEAMII.OriginalSACCEAMII):
        # Rejection sampling and local refinement are data dependent. Measure the same native start.
        probe = MealpyStepAdapter(registered_model(cls)).initialize(
            {**problem, "obj_func": Counter()}, seed=6
        )
        initial = probe.get_nfe()
        assert initial >= adapter.initialization_cost
    limit = initial + 1
    adapter.initialize(problem, seed=6, max_evaluations=limit)
    before = adapter.get_population()
    assert before and adapter.get_nfe() == initial
    adapter.step()
    assert len(problem["obj_func"].calls) == adapter.get_nfe() == limit
    if adapter.interrupted:
        assert adapter.epoch == 0
        for a, b in zip(before, adapter.get_population(), strict=True):
            np.testing.assert_array_equal(a.solution, b.solution)
            assert a.fitness == b.fitness
        assert adapter.finalize().fitness == min(y for _, y in problem["obj_func"].calls)
