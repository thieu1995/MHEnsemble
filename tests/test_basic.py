import json

import numpy as np
import pytest
from conftest import verify
from mealpy import PSO, BinaryVar, FloatVar

from mhensemble import IndependentEnsemble, SequentialEnsemble, StackingEnsemble, WeightedEnsemble
from mhensemble.adapters import OptimizerAdapter
from mhensemble.aggregation import scores, simplex


@pytest.mark.parametrize("limit", [1, 7, 27, 97])
@pytest.mark.parametrize("direction", ["min", "max"])
@pytest.mark.parametrize(
    "kind",
    [
        "independent",
        "parallel",
        "sequential",
        "weighted",
        "elite_population",
        "archive",
        "weights",
        "blocks",
    ],
)
def test_actual_calls(models, problem, limit, direction, kind):
    problem["minmax"] = direction
    choices = dict(
        independent=IndependentEnsemble(models),
        parallel=IndependentEnsemble(models, n_jobs=2),
        sequential=SequentialEnsemble(models),
        weighted=WeightedEnsemble(models),
    )
    model = choices.get(kind, StackingEnsemble(models, models[0], stacking_strategy=kind))
    result = model.set_params(max_evaluations=limit, seed=123).solve(problem)
    verify(result, problem, limit)
    assert result.nfe == limit
    assert json.loads(result.to_json())["fitness"] == result.fitness
    assert all(m.problem is None for m in models)


@pytest.mark.parametrize(
    "transfer",
    [
        "best",
        "population",
        "top_k",
        "archive",
        "mixed",
        "perturbed",
        "opposition",
        "diverse",
        lambda p, n, r: p[:1],
    ],
)
def test_transfer(models, problem, transfer):
    m = SequentialEnsemble(
        models, order=[1, 0, 1], transfer=transfer, seed=1, stage_budgets=[25, 12, 17]
    )
    result = m.solve(problem)
    verify(result, problem, 54)
    assert result.optimizer_evaluations["OriginalDE"] == 42


@pytest.mark.parametrize(
    "method",
    ["uniform", "fitness", "rank", "softmax", "improvement", "hybrid", "diversity", "user"],
)
@pytest.mark.parametrize(
    "aggregation", ["mean", "median", "weighted_median", "elite_centroid", "best"]
)
def test_weighting(models, problem, method, aggregation):
    w = [0, 1] if method == "user" else None
    result = WeightedEnsemble(
        models, weighting=method, aggregation=aggregation, weights=w, max_evaluations=61, seed=5
    ).solve(problem)
    verify(result, problem, 61)
    if aggregation != "best":
        assert sum(result.history.aggregations[0]["weights"].values()) == pytest.approx(1)


class Fixed(OptimizerAdapter):
    def __init__(self, x):
        super().__init__(1)
        self.x = x

    def search(self, problem, seed, starting_solutions):
        problem.obj_func(np.array([self.x]))


def test_two_optima():
    p = dict(bounds=FloatVar((-2.0,), (2.0,)), obj_func=lambda x: (x[0] ** 2 - 1) ** 2)
    result = WeightedEnsemble([Fixed(-1), Fixed(1)], max_evaluations=3).solve(p)
    assert result.nfe == 3 and result.fitness == 0 and abs(result.solution[0]) == 1
    assert result.history.aggregations[0]["fitness"] == 1


def test_stability():
    for method in ["rank", "fitness", "softmax"]:
        assert np.allclose(scores([-1e308, 1e308], method).sum(), 1)
        assert np.allclose(scores([0, 0], method), 0.5)
    w = simplex(np.array([[1, 1, 0], [0, 0, 0]]))
    assert np.allclose(w.sum(axis=1), 1) and np.all(w >= 0)


def test_specs_and_repeat(problem):
    m = IndependentEnsemble(
        [
            PSO.OriginalPSO(1, 10),
            lambda: PSO.OriginalPSO(3, 10),
            dict(name="last", optimizer="OriginalDE", params=dict(epoch=3, pop_size=10)),
        ],
        max_evaluations=81,
        seed=8,
    )
    a = m.solve(problem)
    b = m.solve(problem)
    assert list(a.optimizer_evaluations.values()) == [20, 34, 27]
    assert np.array_equal(a.convergence, b.convergence)
    assert m.get_best() is b and m.get_history() is b.history
    assert len({v[0] for v in a.metadata["seeds"].values()}) == 3
    m.reset()
    with pytest.raises(RuntimeError):
        m.get_best()


def test_discrete(models, problem):
    problem["bounds"] = BinaryVar(n_vars=4)
    for m in [WeightedEnsemble(models), StackingEnsemble(models, models[0], "weights")]:
        with pytest.raises(ValueError, match="FloatVar"):
            m.solve(problem)
    assert IndependentEnsemble(models, max_evaluations=81).solve(problem).nfe == 81
