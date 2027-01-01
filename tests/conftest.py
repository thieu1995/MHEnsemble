from threading import Lock

import numpy as np
import pytest
from mealpy import DE, PSO, FloatVar

from mhensemble.adapters.registry import DISCRETE_SEARCHES, STATEFUL_CLASSES

# Binary and permutation models have their own native equivalence suite.
REAL_CASES = tuple(c for c in STATEFUL_CLASSES if c not in DISCRETE_SEARCHES)


class Counter:
    def __init__(self, fn=lambda x: x @ x):
        self.fn = fn
        self.calls = []
        self.lock = Lock()

    def __call__(self, x):
        y = self.fn(x)
        with self.lock:
            self.calls.append((x.copy(), y))
        return y


@pytest.fixture
def problem():
    return dict(
        bounds=FloatVar(lb=(-5.0,) * 4, ub=(5.0,) * 4),
        obj_func=Counter(),
        log_to=None,
        minmax="min",
    )


@pytest.fixture
def models():
    return [PSO.OriginalPSO(20, 10), DE.OriginalDE(20, 12)]


def verify(result, problem, limit):
    calls = problem["obj_func"].calls
    assert 0 < result.nfe == len(calls) == sum(result.optimizer_evaluations.values()) <= limit
    op = min if problem["minmax"] == "min" else max
    assert result.fitness == op(y for _, y in calls)
    assert any(np.array_equal(x, result.solution) and y == result.fitness for x, y in calls)
    assert result.solution.shape == (4,) and np.all(np.abs(result.solution) <= 5)
    assert result.archive[0].fitness == result.fitness
    assert result.convergence[-1] == result.fitness


def registered_model(cls, epoch=5):
    """Configure legal short native runs for the class under test."""
    import mealpy as m
    from mealpy import BSA, CEM, GSKA, HC, IWO, WOA

    if cls is m.CRO.OCRO:
        epoch = max(4, epoch)
    if cls is m.CHIO.OriginalCHIO:
        return cls(epoch=epoch, pop_size=20, max_age=1)
    if cls is m.PO.OriginalPO:
        return cls(epoch=epoch, pop_size=4)
    overrides = {
        m.MA.OriginalMA: dict(max_local_gens=3),
        m.CHIO.DevCHIO: dict(max_age=1),
        m.EfficientGO.OriginalEfficientGO: dict(inner_evals=32),
        m.SACCEAMII.OriginalSACCEAMII: dict(group_size=2, inner_epoch=2),
        m.L2SMEA.OriginalL2SMEA: dict(n_lines=3, inner_epoch=2),
        m.SADESammon.OriginalSADESammon: dict(n_trials=8),
        m.COCMA.OriginalCOCMA: dict(block_size=2),
        m.HCC.OriginalHCC: dict(block_size=2),
        m.ICA.OriginalICA: dict(empire_count=3),
        m.SARO.OriginalSARO: dict(mu=4),
        m.SARO.DevSARO: dict(mu=4),
        m.CRO.OCRO: dict(restart_count=2),
        m.BSO.ImprovedBSO: dict(m_clusters=2),
        m.BSO.OriginalBSO: dict(m_clusters=2),
        m.EHO.OriginalEHO: dict(n_clans=2),
        m.TLO.ImprovedTLO: dict(n_teachers=2),
        m.SFO.OriginalSFO: dict(pp=0.5),
        m.SFO.ImprovedSFO: dict(pp=0.5),
        BSA.OriginalBSA: dict(ff=4),
        CEM.OriginalCEM: dict(n_best=4),
        HC.SwarmHC: dict(neighbour_size=5),
        GSKA.OriginalGSKA: dict(kg=2),
        IWO.OriginalIWO: dict(seed_max=5),
        WOA.HI_WOA: dict(feedback_max=2),
    }
    return cls(epoch=epoch, pop_size=12, **overrides.get(cls, {}))
