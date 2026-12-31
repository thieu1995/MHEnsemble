"""Dynamic neighborhoods, personal memory and duplicate migrants."""

import mealpy as m
import numpy as np

from mhensemble.adapters import MealpyStepAdapter
from mhensemble.core import EvaluationBudget, ObjectiveEvaluator


def test_equal_positions_keep_distinct_origins(problem):
    ledger = ObjectiveEvaluator(problem, EvaluationBudget(100))
    step = MealpyStepAdapter(m.AOA.OriginalAOA(4, 12)).initialize(
        seed=15, evaluator=ledger, starting_solutions=np.zeros((12, 4))
    )
    for sender in ("alpha", "beta"):
        ledger.evaluate(sender, np.zeros(4))
    step.inject_solutions([ledger.last["alpha"], ledger.last["beta"]], [0, 1])
    assert [p.source for p in step.get_population()[:3]] == ["alpha", "beta", step.name]
    assert step.get_nfe() == 12
    step.model.pop[0] = step.model.pop[0].copy()
    assert step.get_member(0).source == "alpha"
    assert step.step()


def test_hill_climbing_changes_live_neighborhood_size(problem):
    step = MealpyStepAdapter(m.HC.OriginalHC(5, 12, neighbour_size=7)).initialize(problem, seed=1)
    assert len(step.get_population()) == 12
    step.step()
    assert len(step.get_population()) == 7 and step.get_nfe() == 19
    step.inject_solutions([np.zeros(4)])
    assert step.step() and step.get_nfe() == 27


def test_qlesca_does_not_inherit_displaced_actions(problem):
    step = MealpyStepAdapter(m.SCA.QleSCA(4, 12)).initialize(problem, seed=53)
    step.step()
    prior = step.model.pop[3].q_table
    step.inject_solutions([np.zeros(4)], [3])
    table = step.model.pop[3].q_table
    assert table is not prior and table.generator is step.model.generator
    assert np.count_nonzero(table.table) == 0 and np.count_nonzero(prior.table) > 0


def test_gmo_fresh_personal_best(problem):
    step = MealpyStepAdapter(m.GMO.OriginalGMO(4, 12)).initialize(problem, seed=9)
    step.inject_solutions([np.zeros(4)], [0])
    member = step.model.pop[0]
    assert member.local_target is not member.target and member.local_target.fitness == 0
    assert not np.shares_memory(member.solution, member.local_solution)
    assert np.all(np.abs(member.velocity) <= step.model.velocity_bound)
    assert step.step()
