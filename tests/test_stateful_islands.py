"""Exercise the whole registry in a heterogeneous two-way migration."""

import mealpy as m
import numpy as np
import pytest
from conftest import Counter, registered_model

from mhensemble import IslandEnsemble
from mhensemble.adapters import STATEFUL_CLASSES


@pytest.mark.parametrize("cls", STATEFUL_CLASSES)
def test_bidirectional_stateful_exchange(cls):
    lower = np.array([-6.0, -3.0, -7.0, -1.5])
    upper = np.array([2.0, 8.0, 3.0, 6.0])
    center = np.array([0.12, -0.34, 0.56, 1.23])
    objective = Counter(lambda x: np.sum((x - center) ** 2) - 7)
    problem = dict(
        bounds=m.FloatVar(tuple(lower), tuple(upper)), obj_func=objective, minmax="min", log_to=None
    )
    model = IslandEnsemble(
        {"tested": registered_model(cls, 4), "partner": m.DE.OriginalDE(4, 10)},
        seed=87,
        topology="bidirectional_ring",
        migration_interval=1,
        migration_size=2,
        replacement="worst",
        max_evaluations=4000,
    )
    result = model.solve(problem)
    assert result.nfe == len(objective.calls) == sum(result.optimizer_evaluations.values()) <= 4000
    assert result.fitness == min(y for _, y in objective.calls)
    trials = np.array([x for x, _ in objective.calls])
    assert np.all(trials >= lower) and np.all(trials <= upper)
    accepted = {(e["source"], e["destination"]) for e in result.migration_history if e["accepted"]}
    assert accepted == {("tested", "partner"), ("partner", "tested")}
    assert objective.fn(result.solution) == pytest.approx(result.fitness)
