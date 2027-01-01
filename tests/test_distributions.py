"""Check that receiving a record changes where the next generation samples."""

import mealpy as m
import numpy as np
import pytest
from conftest import registered_model

from mhensemble.adapters import MealpyStepAdapter
from mhensemble.adapters.registry import DISTRIBUTION_STRATEGIES


@pytest.mark.parametrize("cls", DISTRIBUTION_STRATEGIES)
def test_record_translation_and_ancestry(cls, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=31)
    assert step.step()
    opt = step.model
    before = {
        key: np.array(getattr(opt, key), copy=True)
        for key in ("pc", "ps", "step", "scale", "cov", "factor", "inverse")
        if hasattr(opt, key) and isinstance(getattr(opt, key), (float, np.ndarray))
    }
    step.inject_solutions([np.zeros(4)], [0])
    assert opt._record.target.fitness == 0
    assert step.get_best().source == step.name
    if opt.pop_size > 1:
        np.testing.assert_array_equal(opt.mean, np.zeros(4))
        step.inject_solutions([np.full(4, 4.0)], [1])
        np.testing.assert_array_equal(opt.mean, np.zeros(4))
    elif cls is not m.RES.OriginalRES:
        assert opt.ancestors == []
    for key, value in before.items():
        np.testing.assert_array_equal(getattr(opt, key), value)
    assert step.step()


def test_sampling_uses_translated_mean(problem):
    step = MealpyStepAdapter(m.SNES.OriginalSNES(epoch=5, pop_size=8, sigma=0.03))
    step.initialize(problem, seed=27)
    step.inject_solutions([np.zeros(4)], [0])
    assert step.step()
    assert max(np.linalg.norm(p.solution) for p in step.get_population()) < 0.5
