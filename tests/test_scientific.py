"""Analytic invariants and matched benchmark exports."""

import json

import numpy as np
import pytest
from conftest import Counter, verify

import mhensemble as mh
from benchmarks.problems import FUNCTIONS
from benchmarks.problems import problem as benchmark
from benchmarks.run import run


@pytest.mark.parametrize(
    "fn",
    [
        *(spec[0] for spec in FUNCTIONS.values()),
        lambda x: 4.0,
        lambda x: np.sum((x - 1.7) ** 2),
        lambda x: x @ x - 100.0,
        lambda x: -x @ x,
    ],
)
@pytest.mark.parametrize("direction", ["min", "max"])
def test_known_objectives(fn, direction, models, problem):
    problem.update(obj_func=Counter(fn), minmax=direction)
    result = mh.WeightedEnsemble(models, weighting="softmax", max_evaluations=67, seed=88).solve(
        problem
    )
    verify(result, problem, 67)
    sign = 1 if direction == "min" else -1
    assert np.all(sign * np.diff(result.convergence) <= 0)
    assert sum(c["improvement"] for c in result.optimizer_contributions.values()) == pytest.approx(
        sign * (result.convergence[0] - result.convergence[-1])
    )


@pytest.mark.parametrize("mode", ["selection", "weighted"])
def test_block_composition(mode, models, problem):
    r = mh.StackingEnsemble(
        models,
        models[1],
        "blocks",
        blocks=[[0, 2], [1, 3]],
        block_mode=mode,
        max_evaluations=151,
        reserve=51,
        seed=24,
    ).solve(problem)
    verify(r, problem, 151)
    assert r.optimizer_evaluations["@final"] == 51
    bases = np.array([p.solution for k, p in r.optimizer_results.items() if k != "@final"])
    for x, _ in problem["obj_func"].calls[100:]:
        assert np.all(x >= bases.min(axis=0) - 1e-12) and np.all(x <= bases.max(axis=0) + 1e-12)
        if mode == "selection":
            for block in [[0, 2], [1, 3]]:
                assert any(np.array_equal(x[block], p[block]) for p in bases)


def test_graph_callbacks_and_stagnation(problem, models):
    problem["obj_func"] = Counter(lambda x: 1.0)
    r = mh.IslandEnsemble(
        models,
        topology=[[0, 1], [0, 0]],
        stagnation=1,
        selection=lambda pop, k, rng: pop[:k],
        replacement=lambda pop, p, ids, rng: ids[0],
        acceptance=lambda point, target: False,
        seed=42,
        max_evaluations=121,
    ).solve(problem)
    assert r.migration_history
    for e in r.migration_history:
        assert not e["accepted"] and e["trigger"] == "stagnation" and e["source"] == "OriginalPSO"


@pytest.mark.parametrize("sharing", ["global_best", "archive"])
def test_exchange_cost(sharing, models, problem):
    r = mh.CooperativeEnsemble(
        models,
        sharing=sharing,
        diversity_threshold=100,
        reevaluate=True,
        replacement="random",
        seed=42,
        max_evaluations=168,
    ).solve(problem)
    verify(r, problem, 168)
    assert sum(a["used"] for a in r.allocation_history) == r.nfe
    assert any(a["kind"] == "migration" for a in r.allocation_history)
    assert all(e["trigger"] == "diversity" for e in r.migration_history)


def test_equal_budget_export(tmp_path):
    config = dict(
        output=str(tmp_path),
        functions=["sphere", "ackley", "griewank"],
        dimensions=[5],
        methods=["PSO", "cooperative", "weighted"],
        workers=2,
        seed=30,
        runs=2,
        ensemble_size=2,
        budget=85,
        population=12,
        reference="PSO",
    )
    rows = run(config)
    assert len(rows) == 18 and all(r["nfe"] == 85 for r in rows)
    assert len(json.loads((tmp_path / "ranking.json").read_text())) == 3
    assert (tmp_path / "statistics.json").is_file()
    assert len((tmp_path / "raw.csv").read_text().splitlines()) == 19


@pytest.mark.parametrize(
    "name", ["opfunu_sphere", "opfunu_ackley", "cec2014_f1", "cec2017_f1", "gear_ratio"]
)
def test_optional_suites(name, models):
    pytest.importorskip("enoppy" if name == "gear_ratio" else "opfunu")
    r = mh.IndependentEnsemble(models, seed=7, max_evaluations=65).solve(benchmark(name, 10))
    assert r.nfe == 65 and np.isfinite(r.fitness)
