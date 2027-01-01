"""Verify measured population members across repeated multi-slot transfers."""

import mealpy as m
import numpy as np
import pytest
from conftest import Counter, registered_model

from mhensemble.adapters import MealpyStepAdapter
from mhensemble.adapters.registry import (
    ADAPTIVE_POPULATIONS,
    COEVOLUTION,
    DESIGN_SEARCHES,
    DISTRIBUTION_STRATEGIES,
    GROUPED_SEARCHES,
    LOCAL_TRAJECTORIES,
    MODEL_SEARCHES,
    SOCIAL_SEARCHES,
    STRUCTURED_POPULATIONS,
)

RECIPIENTS = (
    *GROUPED_SEARCHES,
    *STRUCTURED_POPULATIONS,
    *COEVOLUTION,
    *DISTRIBUTION_STRATEGIES,
    *DESIGN_SEARCHES,
    *SOCIAL_SEARCHES,
    *MODEL_SEARCHES,
    *LOCAL_TRAJECTORIES,
    *ADAPTIVE_POPULATIONS,
)


@pytest.mark.parametrize("cls", RECIPIENTS)
@pytest.mark.parametrize("dim,seed,direction", [(6, 12, "min"), (9, 1, "max"), (5, 17, "min")])
def test_repeated_migration(cls, dim, seed, direction):
    objective = Counter(lambda x: np.sum((x - 0.5) ** 2) - 2)
    problem = dict(
        bounds=m.FloatVar(lb=(-3.0,) * dim, ub=(6.0,) * dim),
        obj_func=objective,
        minmax=direction,
        log_to=None,
    )
    model = registered_model(cls, epoch=8)
    params = model.get_parameters()
    if model.pop_size == 12 and "pop_size" in params:
        model = cls(**{**params, "pop_size": 20})
    step = MealpyStepAdapter(model).initialize(problem, seed=seed, max_evaluations=12000)
    measured = set()
    offset = 0
    for generation in range(7):
        assert step.step()
        # Growing and shrinking populations can have different slots each round.
        size = len(step.get_population())
        slots = list(dict.fromkeys((size - 1, 0, size // 2)))
        before = step.get_nfe()
        with step.migration_batch():
            for slot in slots:
                row = np.random.default_rng(seed + generation + slot).uniform(-3, 6, dim)
                assert step.inject_solutions([row], [slot]) == 1
        assert step.get_nfe() == before + len(slots) == len(objective.calls)
        measured.update((tuple(x), y) for x, y in objective.calls[offset:])
        offset = len(objective.calls)
        for point in step.get_population():
            assert (tuple(point.solution), point.fitness) in measured
    assert step.step()
    assert step.epoch == 8 and step.get_nfe() == len(objective.calls) <= 12000
    best = min if direction == "min" else max
    assert step.evaluator.best.fitness == best(y for _, y in objective.calls)
