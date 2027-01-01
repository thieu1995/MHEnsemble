"""Account for every distinct optimizer class in the pinned PyPI release."""

import mealpy as m
import pytest

from mhensemble import IndependentEnsemble, IslandEnsemble
from mhensemble.adapters import (
    MULTITASK_CLASSES,
    STATEFUL_CLASSES,
    MealpyAdapter,
    MealpyStepAdapter,
    capabilities,
)
from mhensemble.adapters.registry import NO_EVOLUTION


def test_entire_published_registry():
    native = set(m.get_all_optimizers(verbose=False).values())
    verified = set(STATEFUL_CLASSES)
    multi = set(MULTITASK_CLASSES)
    assert not verified.intersection(multi)
    assert not set(NO_EVOLUTION).intersection(verified | multi)
    assert native == verified | multi | set(NO_EVOLUTION)
    assert {c for c in native if c.evolve is m.Optimizer.evolve} == set(NO_EVOLUTION)


def test_no_native_evolution_or_hidden_fallback(problem):
    opt = m.GWO.DS_GWO(epoch=5, pop_size=12)
    opt.solve(problem, mode="single", seed=31)
    assert len(problem["obj_func"].calls) == opt.nfe_counter == 12
    assert (
        len(opt.history.list_global_best_fit) == 5
        and len(set(opt.history.list_global_best_fit)) == 1
    )
    caps = capabilities(opt)
    assert not (caps.black_box or caps.stateful or caps.restart_transfer or caps.parallel)
    assert "no native evolution" in caps.unsupported_reason
    problem["obj_func"].calls.clear()
    with pytest.raises(ValueError, match="no native evolution"):
        MealpyStepAdapter(opt)
    with pytest.raises(ValueError, match="no native evolution"):
        MealpyAdapter(opt).solve(problem, max_evaluations=100)
    for model in [
        IndependentEnsemble([opt]),
        IslandEnsemble([m.DE.OriginalDE(4, 10), opt]),
        IslandEnsemble([opt, opt], execution_mode="restart"),
    ]:
        with pytest.raises(ValueError, match="no native evolution"):
            model.solve(problem)
    assert not problem["obj_func"].calls
