"""Budget, repair, provenance and lifecycle invariants."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import sleep

import mealpy as m
import numpy as np
import pytest
from conftest import REAL_CASES, Counter, registered_model, verify

import mhensemble as mh
from mhensemble.adapters import MealpyAdapter, MealpyStepAdapter, OptimizerAdapter
from mhensemble.core import BudgetExhausted, allocate
from mhensemble.core.problem import normalize


def test_concurrent_claims_and_source_limits():
    b = mh.EvaluationBudget(33)

    def work(i):
        try:
            return b.claim(str(i % 4), 9)
        except BudgetExhausted:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(work, range(300)))
    assert sorted(i for i in ids if i) == list(range(1, 34))
    assert max(b.counts.values()) <= 9 and b.remaining == 0
    assert allocate(8, [3, 2]).tolist() == [5, 3]
    assert allocate(7, [1, 0, 0], maximum=3).tolist() == [3, 2, 2]


def test_wall_clock(problem, models):
    def slow(x):
        sleep(0.06)
        return x @ x

    problem["obj_func"] = Counter(slow)
    result = mh.CooperativeEnsemble(models, max_time=0.04).solve(problem)
    verify(result, problem, 1)
    assert result.termination_reason == "max_time"


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_archive(direction, sign):
    a = mh.EliteArchive(3, direction, tolerance=1e-5)
    x = np.array([1.0])
    context = object()
    p = mh.Candidate(x, 0, "test", nfe=7, context=context)
    x[:] = 99
    assert a.add(p)
    assert a.top()[0].evaluated_for(context)
    assert not a.top()[0].evaluated_for(object())
    assert not a.add(mh.Candidate([1.000001], sign, "duplicate"))
    for i in [3, 2, 5, 8]:
        a.add(mh.Candidate([i], i * sign, "test"))
    assert len(a) == 3 and a.select(1)[0].solution[0] == 1
    assert a.select(2, "diverse")[-1].solution[0] == 3
    assert len({p.fitness for p in a.select(3, "random", rng=42)}) == 3
    assert a.remove().solution[0] == 3
    assert a.add(mh.Candidate([1], -sign, "better"))
    assert len(a) == 2 and a.top(1)[0].source == "better"
    with pytest.raises(ValueError):
        a.add(mh.Candidate([1, 2], 0, "wrong"))
    with pytest.raises(ValueError):
        a.select(1, "missing")


def test_subclass_probe_isolation(models):
    calls = []

    class Mixed(m.Problem):
        def obj_func(self, x):
            values = self.decode_solution(x)
            calls.append(values)
            return values["i"] ** 2 + sum(values["b"]) + values["r"] ** 2

    p = Mixed(
        bounds=[
            m.IntegerVar(-5, 4, name="i"),
            m.BinaryVar(3, name="b"),
            m.FloatVar(-1.0, 0.5, name="r"),
        ],
        log_to=None,
    )
    assert p.n_objs == 1 and len(calls) == 1
    initial = p.bounds[0].generator.bit_generator.state
    r = mh.SequentialEnsemble(models, transfer="top_k", max_evaluations=93, seed=8).solve(p)
    assert r.nfe == len(calls) - 1 == 93
    assert p.bounds[0].generator.bit_generator.state == initial
    assert p.seed is None and r.fitness == p.obj_func(r.solution)


def test_permutation_transfer(models):
    p = m.Problem(bounds=m.PermutationVar(valid_set=(0, 1, 2, 3), name="p"), log_to=None)

    def objective(x):
        v = p.decode_solution(x)["p"]
        assert sorted(v) == [0, 1, 2, 3]
        return np.sum(np.abs(v - np.arange(4)))

    r = mh.SequentialEnsemble(models, transfer="population", seed=54, max_evaluations=93).solve(
        dict(bounds=p.bounds, obj_func=objective)
    )
    assert r.fitness == objective(r.solution)


def test_repair_validation_and_extra_probes(problem, models):
    problem["repair"] = lambda x: np.clip(x, -1, 1)
    problem["validate"] = lambda x: np.max(abs(x)) <= 1

    class Probe(OptimizerAdapter):
        def search(self, problem, seed, starting_solutions):
            assert problem.n_objs == 1
            problem.obj_func(np.zeros(4))

    r = mh.IndependentEnsemble([Probe(10), models[1]], max_evaluations=32).solve(problem)
    verify(r, problem, 32)
    assert r.optimizer_evaluations["Probe"] == 2
    assert all(np.max(abs(x)) <= 1 for x, y in problem["obj_func"].calls)
    problem["validate"] = lambda x: False
    with pytest.raises(ValueError, match="validation"):
        mh.IndependentEnsemble(models).solve(problem)


def test_error_policy_and_invalid_data(problem, models):
    class Bad(OptimizerAdapter):
        def search(self, problem, seed, starting_solutions):
            problem.obj_func(np.ones(4))
            raise RuntimeError("deliberate failure")

    model = mh.IndependentEnsemble([Bad(1), models[0]], seed=5, max_evaluations=32)
    with pytest.raises(RuntimeError, match="deliberate"):
        model.solve(problem)
    problem["obj_func"].calls.clear()
    r = model.set_params(error_policy="skip").solve(problem)
    verify(r, problem, 32)
    assert "Bad" in r.metadata["errors"]
    for bad in [np.inf, np.nan, [1, 2], 1j]:
        with pytest.raises(ValueError, match="single finite"):
            mh.IndependentEnsemble(models).solve(dict(problem, obj_func=lambda x, bad=bad: bad))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_jobs": 0},
        {"max_evaluations": False},
        {"max_evaluations": 1.5},
        {"max_time": 0},
        {"archive_size": -1},
        {"archive_tolerance": -1},
        {"execution_mode": "step"},
        {"error_policy": "ignore"},
        {"seed": -1},
        {"allocation": "invalid"},
        {"budget_ratios": [1, -1]},
        {"budget_ratios": [0, 0]},
        {"budget_ratios": [1, np.nan]},
    ],
)
def test_reject_before_any_calls(models, problem, kwargs):
    with pytest.raises(ValueError):
        mh.IndependentEnsemble(models, **kwargs).solve(problem)
    assert not problem["obj_func"].calls


def test_identifiers_and_settings(models, problem):
    for specs in [
        [],
        [dict(optimizer="no_such_class")],
        [dict(name="a", optimizer=models[0])] * 2,
        {"@reserved": models[0]},
    ]:
        with pytest.raises(ValueError):
            mh.IndependentEnsemble(specs).solve(problem)
    model = mh.SequentialEnsemble(models)
    with pytest.raises(ValueError, match="n_jobs=1"):
        model.set_params(n_jobs=2)
    with pytest.raises(ValueError):
        model.set_params(optimizer=1)
    assert model.get_params()["n_jobs"] == 1
    with pytest.raises(TypeError):
        mh.IndependentEnsemble([object()]).solve(problem)
    with pytest.raises(ValueError):
        mh.IndependentEnsemble([m.DE.JADE(5, 5)]).solve(problem)


@pytest.mark.parametrize("cls", REAL_CASES)
def test_verified_black_box(cls, problem):
    source = registered_model(cls, 3)
    adapter = MealpyAdapter(source)
    adapter.configure_problem(normalize(problem))
    x = np.zeros((adapter.pop_size, 4))
    x[1:] = np.random.default_rng(24).uniform(-3, 3, x[1:].shape)
    original = x.copy()
    if adapter.supports_starts:
        p = adapter.solve(problem, max_evaluations=4000, seed=24, starting_solutions=x)
        assert p.fitness == 0 and np.array_equal(x, original)
    else:
        with pytest.raises(ValueError, match="starting_solutions"):
            adapter.solve(problem, max_evaluations=4000, seed=24, starting_solutions=x)
        p = adapter.solve(problem, max_evaluations=4000, seed=24)
        assert p.fitness == min(y for _, y in problem["obj_func"].calls)
    final_size = {
        m.SHADE.OriginalL_SHADE: 4,
        m.HC.OriginalHC: 50,
        m.ORCA.OriginalOrcaOA: 11,
        m.SA.OriginalSA: 2,
        m.SA.GaussianSA: 2,
        m.SARO.DevSARO: 24,
        m.SARO.OriginalSARO: 24,
        m.DE.SAP_DE: adapter.model.pop_size,
        m.LSHADEcnEpSin.OriginalLSHADEcnEpSin: getattr(adapter.model, "NP", None),
        m.COLSHADE.OriginalCOLSHADE: 4,
        m.EnMODE.OriginalEnMODE: 4,
        m.MRAS.OriginalMRAS: len(adapter.model.pop),
        m.FFA.OriginalFFA: adapter.pop_size + source.epoch,
        m.TS.OriginalTS: source.epoch + 1,
        m.IPSO.OriginalIPSO: 1 + source.epoch,
    }.get(cls, adapter.pop_size)
    assert (
        len(adapter.population) == final_size
        and len(adapter.history.list_global_best_fit) == source.epoch
    )
    assert all(xx @ xx == pytest.approx(y) for xx, y in adapter.population)
    assert adapter.nfe == len(problem["obj_func"].calls)
    assert source.problem is None and source.pop is None
    p = adapter.solve(problem, max_evaluations=2, seed=51)
    assert p.nfe <= 2 and adapter.nfe == 2 and adapter.best is None


def test_history_and_json(models, problem, tmp_path):
    model = mh.SequentialEnsemble(
        models,
        order=[0, 1],
        early_stopping=lambda name, best, used: True,
        save_population=True,
        seed=2,
        max_evaluations=91,
    )
    result = model.solve(problem)
    assert result.termination_reason == "early_stopping" and result.history.populations
    assert model.get_statistics() == result.optimizer_contributions
    result.metadata.update(scalar=np.float32(2.5), array=np.arange(2), function=lambda: 3)
    model.export_results(tmp_path / "run.json")
    data = json.loads((tmp_path / "run.json").read_text())
    assert data["metadata"]["scalar"] == 2.5 and data["metadata"]["array"] == [0, 1]
    assert data["metadata"]["function"] == "<function>"
    reduced = model.set_params(save_history=False, save_population=False).solve(problem)
    assert not reduced.history.global_best and not reduced.allocation_history
    assert reduced.fitness == result.fitness


def test_cross_context_reevaluation(problem, models):
    a = MealpyStepAdapter(models[0]).initialize(problem, seed=4)
    b = MealpyStepAdapter(models[1]).initialize(
        dict(problem, obj_func=lambda x: x @ x + 10), seed=4
    )
    incoming = a.get_best()
    n = b.get_nfe()
    b.inject_solutions([incoming], [0])
    assert b.get_nfe() == n + 1
    assert b.get_population()[0].fitness == pytest.approx(incoming.fitness + 10)
    with pytest.raises(ValueError):
        b.inject_solutions([incoming, incoming], [0, 0])


@pytest.mark.parametrize("cls", REAL_CASES)
def test_threaded_restart_compatibility(cls, problem):
    base = registered_model(cls, 60)
    independent = mh.IndependentEnsemble([base, base], n_jobs=2, seed=23, max_evaluations=90)
    result = independent.solve(problem)
    verify(result, problem, 90)
    assert result.nfe == 90
    serial = independent.set_params(n_jobs=1).solve(problem)
    np.testing.assert_array_equal(serial.solution, result.solution)
    problem["obj_func"].calls.clear()
    model = mh.IslandEnsemble(
        [base, base],
        migration_interval=1,
        execution_mode="restart",
        replacement="worst",
        seed=25,
        max_evaluations=105,
    )
    if not MealpyAdapter(base).supports_starts:
        with pytest.raises(ValueError, match="Restart"):
            model.solve(problem)
        assert not problem["obj_func"].calls
        return
    result = model.solve(problem)
    verify(result, problem, 105)
    assert result.migration_history and result.nfe == 105


@pytest.mark.parametrize(
    "cls",
    [
        mh.AdaptiveEnsemble,
        mh.CooperativeEnsemble,
        mh.IslandEnsemble,
        mh.BanditEnsemble,
        mh.LearnedEnsemble,
    ],
)
def test_truncated_initialization(cls, problem, models):
    r = cls(models, seed=25, max_evaluations=7).solve(problem)
    verify(r, problem, 7)
    assert min(r.optimizer_evaluations.values()) > 0 and r.metadata["partial_initialization"]


@pytest.mark.parametrize(
    "update",
    [
        {"obj_func": None},
        {"minmax": "minimize"},
        {"obj_weights": [1, 2]},
        {"repair": lambda x: np.full(4, 10.0)},
        {"repair": lambda x: x[:2]},
    ],
)
def test_invalid_problem(update, problem, models):
    with pytest.raises(ValueError):
        mh.IndependentEnsemble(models, max_evaluations=42).solve(dict(problem, **update))
    assert not problem["obj_func"].calls


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weighting": "unknown"},
        {"aggregation": "unknown"},
        {"weighting": "user"},
        {"temperature": 0, "weighting": "softmax"},
    ],
)
def test_invalid_weighting(kwargs, models, problem):
    with pytest.raises(ValueError):
        mh.WeightedEnsemble(models, **kwargs).solve(problem)
    assert not problem["obj_func"].calls


def test_stochastic_resampling_credit(problem, models):
    # A new measurement can improve the record even at an unchanged location.
    observations = []

    def decreasing(x):
        observations.append(x.copy())
        return -len(observations)

    problem["obj_func"] = decreasing
    r = mh.CooperativeEnsemble(
        models,
        seed=2,
        max_evaluations=108,
        migration_interval=1,
        replacement="worst",
        reevaluate=True,
    ).solve(problem)
    assert r.nfe == len(observations)
    rescored = sum(c["migration_improvements"] for c in r.optimizer_contributions.values())
    assert rescored == len(r.migration_history) > 0
    assert (
        sum(c["improvements"] for c in r.optimizer_contributions.values()) + rescored == r.nfe - 1
    )
    assert r.archive[0].fitness == r.fitness


@pytest.mark.parametrize("stateful", [False, True])
def test_repaired_pso_memory(stateful, problem, models):
    problem["repair"] = lambda x: np.clip(x, -1.0, 1.0)
    if stateful:
        adapter = MealpyStepAdapter(models[0]).initialize(problem, seed=2)
    else:
        adapter = MealpyAdapter(models[0])
        adapter.solve(problem, max_evaluations=10, seed=2)
    for particle in adapter.model.pop:
        assert np.all(abs(particle.local_solution) <= 1)
        assert particle.local_solution @ particle.local_solution == particle.local_target.fitness
    assert len(problem["obj_func"].calls) == 10


def test_skipped_failed_call_keeps_evaluation_axis(models, problem):
    from mhensemble.analysis import incumbent_at

    attempts = []

    def flaky(x):
        attempts.append(x)
        if len(attempts) == 1:
            raise ArithmeticError("unavailable observation")
        return x @ x

    result = mh.IndependentEnsemble(models, seed=5, max_evaluations=25, error_policy="skip").solve(
        dict(problem, obj_func=flaky)
    )
    assert result.nfe == len(attempts) == 25
    assert result.history.global_best[0]["nfe"] == 2
    assert incumbent_at(result, [25])[0] == result.fitness
    with pytest.raises(ValueError):
        incumbent_at(result, [1])
