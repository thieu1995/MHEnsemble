import numpy as np
import pytest
from conftest import verify

from mhensemble import AdaptiveEnsemble, BanditEnsemble, LearnedEnsemble
from mhensemble.allocation import POLICIES, BanditPolicy
from mhensemble.core import allocate


@pytest.mark.parametrize(
    "method",
    [
        "uniform",
        "static",
        "improvement",
        "relative",
        "per_evaluation",
        "success_rate",
        "rank",
        "softmax",
        "probability_matching",
        "adaptive_pursuit",
        lambda observations, previous: previous,
    ],
)
@pytest.mark.parametrize("mode", ["stateful", "restart"])
def test_adaptive(models, problem, method, mode):
    model = AdaptiveEnsemble(
        models,
        execution_mode=mode,
        max_evaluations=233,
        seed=3,
        warmup_budget=22,
        allocation_interval=53,
        min_allocation=5,
        max_allocation=40,
        allocation=method,
        weights=[1, 3],
        ema=0.3,
        stagnation=2,
    )
    r = model.solve(problem)
    verify(r, problem, 233)
    assert min(r.optimizer_evaluations.values()) >= 22
    assert any("share" in e for e in r.history.selections)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("mode", ["stateful", "restart"])
@pytest.mark.parametrize(
    "reward", ["absolute", "relative", "per_evaluation", "binary", "global_best", "rank"]
)
def test_bandits(models, problem, policy, mode, reward):
    problem["minmax"] = "max"
    m = BanditEnsemble(
        models,
        execution_mode=mode,
        policy=policy,
        selection_interval=21,
        reward=reward,
        max_evaluations=211,
        seed=22,
        window=3,
    )
    r = m.solve(problem)
    verify(r, problem, 211)
    assert all(0 <= e["reward"] <= 1 for e in r.history.selections)
    assert sum(r.metadata["bandit"]["pulls"]) == len(r.history.selections)
    assert np.array_equal(m.solve(problem).convergence, r.convergence)


@pytest.mark.parametrize("mode", ["stateful", "restart"])
@pytest.mark.parametrize("selection", ["offline", "dynamic"])
def test_learning(models, problem, selection, mode):
    linear = pytest.importorskip("sklearn.linear_model")
    m = LearnedEnsemble(
        models,
        estimator=linear.Ridge(),
        selection=selection,
        selection_interval=25,
        execution_mode=mode,
        max_evaluations=228,
        seed=17,
    )
    X, y, cost = m.collect_training_data(problem)
    assert X.shape == (len(y), 14) and (y >= 0).all() and cost == len(problem["obj_func"].calls)
    assert np.all(X[:-1, 7] > X[1:, 7])
    m.fit(X, y)
    problem["obj_func"].calls.clear()
    problem["obj_func"].fn = lambda x: np.sum((x - 2) ** 2)
    result = m.solve(problem)
    verify(result, problem, 228)
    predictions = [s for s in result.history.selections if s.get("predictions") is not None]
    assert len(predictions) == 1 if selection == "offline" else len(predictions) > 1


@pytest.mark.parametrize("cls", [AdaptiveEnsemble, BanditEnsemble, LearnedEnsemble])
@pytest.mark.parametrize("limit", [1, 9, 11, 29])
def test_tiny_budget(models, problem, limit, cls):
    r = cls(models, max_evaluations=limit, seed=1).solve(problem)
    verify(r, problem, limit)
    assert r.nfe == limit


def test_budget_math():
    for n in range(3, 100):
        a = allocate(n, [10, 0, 3], 1, maximum=(n + 2) // 3)
        assert a.sum() == n and a.min() >= 1 and a.max() <= (n + 2) // 3
    with pytest.raises(ValueError):
        allocate(3, [1, 1], 2)
    policy = BanditPolicy(2, "sliding_window_ucb", np.random.default_rng(1), window=2)
    for i in [0, 1, 1]:
        policy.update(i, 0.4)
    assert policy.select([0, 1]) == 0
