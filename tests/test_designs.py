"""Dimension-dependent designs, shadow swarms and measured group databases."""

import mealpy as m
import numpy as np
import pytest
from conftest import registered_model, verify

from mhensemble import IslandEnsemble
from mhensemble.adapters import MealpyStepAdapter
from mhensemble.adapters.registry import DESIGN_SEARCHES


@pytest.mark.parametrize("cls", DESIGN_SEARCHES)
def test_native_design_size_and_rebinding(cls, problem):
    model = cls(epoch=4)
    step = MealpyStepAdapter(model)
    if model.pop_size is None:
        with pytest.raises(ValueError, match="initialization_cost_for"):
            _ = step.initialization_cost
    for d in (4, 6):
        local = dict(problem, bounds=m.FloatVar(lb=(-3.0,) * d, ub=(3.0,) * d))
        calls = len(problem["obj_func"].calls)
        size = step.initialization_cost_for(local)
        assert len(problem["obj_func"].calls) == calls
        step.initialize(local, seed=5)
        assert size == step.model.pop_size == len(step.get_population())
        assert len(problem["obj_func"].calls) == calls + step.get_nfe()
        step.initialize(local, seed=5, max_evaluations=size - 1)
        assert step.interrupted and step.get_nfe() == size - 1


@pytest.mark.parametrize(
    "cls", [c for c in DESIGN_SEARCHES if c is not m.NelderMead.OriginalNelderMead]
)
def test_measured_archive_and_nested_swarms(cls, problem):
    step = MealpyStepAdapter(registered_model(cls)).initialize(problem, seed=18)
    assert step.step()
    opt = step.model
    length = len(opt.archive)
    step.inject_solutions([np.zeros(4), np.ones(4)], [0, 11])
    assert len(opt.archive) == length + 2
    assert opt.archive[-2] is opt.pop[0]
    assert opt.archive[-1] is opt.pop[11]
    if cls is m.SACCEAMII.OriginalSACCEAMII:
        assert all(db[-1] is opt.pop[11] for db in opt.databases)
    elif cls is m.SAMSO.OriginalSAMSO:
        assert opt.particles[0] is opt.pop[0]
        assert not opt.velocity[0].any()
    elif cls is m.SACOSO.OriginalSACOSO:
        np.testing.assert_array_equal(opt.fes[0], opt._encode(opt.pop[0].solution))
        np.testing.assert_array_equal(opt.previous[0], opt.personal[0])
        assert opt.social_values[-1] == 4 and not opt.delta[-1].any()
    assert step.step()
    assert all(a.solution @ a.solution == pytest.approx(a.target.fitness) for a in opt.archive)


@pytest.mark.parametrize("mode", ["restart", "stateful"])
def test_automatic_design_across_islands(mode, problem):
    model = IslandEnsemble(
        [
            m.NelderMead.OriginalNelderMead(20),
            m.EfficientGO.OriginalEfficientGO(20, inner_evals=16),
        ],
        max_evaluations=185,
        seed=43,
        execution_mode=mode,
        migration_interval=1,
        replacement="worst",
    )
    result = model.solve(problem)
    verify(result, problem, 185)
    assert result.migration_history
