"""Stage-local early stopping must not terminate a whole chain."""

import json

import numpy as np
import pytest
from conftest import Counter, verify

from mhensemble import SequentialEnsemble
from mhensemble.adapters import OptimizerAdapter


@pytest.mark.parametrize("mode", ["black_box", "stateful"])
@pytest.mark.parametrize("direction", ["min", "max"])
@pytest.mark.parametrize("carry", [True, False])
def test_patience_redistribution(mode, direction, carry, problem, models):
    problem.update(minmax=direction, obj_func=Counter(lambda x: -4.0))
    model = SequentialEnsemble(
        models,
        order=[0, 1, 0],
        stage_budgets=[25, 20, 25],
        stage_patience=[4, 13, None],
        max_evaluations=70,
        seed=45,
        redistribute=carry,
        execution_mode=mode,
    )
    r = model.solve(problem)
    verify(r, problem, 70)
    stages = json.loads(r.to_json())["metadata"]["stages"]
    assert [s["used"] for s in stages] == [5, 14, 51 if carry else 25]
    assert [s["stopped"] for s in stages] == [True, True, False]
    assert r.nfe == (70 if carry else 44)
    assert r.optimizer_evaluations["OriginalDE"] == 14
    assert all(s["best"]["fitness"] == -4 for s in stages)
    assert sum(e["used"] for e in r.allocation_history) == r.nfe


class SuccessivePoint(OptimizerAdapter):
    def __init__(self):
        super().__init__(1)

    def search(self, problem, seed, starting_solutions):
        problem.obj_func(np.full(4, 1.0 if starting_solutions is None else 2.0))


def test_repeated_source_uses_latest_own_elite(problem, models):
    m = SequentialEnsemble(
        [SuccessivePoint(), models[0]],
        order=[0, 0, 1],
        stage_budgets=[1, 1, 10],
        max_evaluations=12,
        seed=13,
    )
    r = m.solve(problem)
    np.testing.assert_array_equal(problem["obj_func"].calls[2][0], np.full(4, 2.0))
    assert r.optimizer_results["SuccessivePoint"].fitness == 4
    assert r.metadata["stages"][1]["best"].fitness == 16


@pytest.mark.parametrize("mode", ["black_box", "stateful"])
def test_last_stage_and_no_history(mode, problem, models):
    problem.update(obj_func=Counter(lambda x: 2.0))
    r = SequentialEnsemble(
        models,
        execution_mode=mode,
        max_evaluations=111,
        stage_patience=2,
        save_history=False,
        seed=2,
    ).solve(problem)
    assert r.termination_reason == "early_stopping" and r.nfe == 6
    assert "stages" not in r.metadata


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(stage_patience=[1]),
        dict(stage_patience=0),
        dict(stage_patience=[2, -1]),
        dict(early_stopping=True),
        dict(transfer="unknown"),
    ],
)
def test_invalid_stages_fail_early(kwargs, models, problem):
    with pytest.raises(ValueError):
        SequentialEnsemble(models, **kwargs).solve(problem)
    assert not problem["obj_func"].calls
