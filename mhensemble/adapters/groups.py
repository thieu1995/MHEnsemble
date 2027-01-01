"""Synchronize flat migration slots with native nested populations."""

import mealpy as m
import numpy as np
from mealpy.utils.agent import Agent


def _replace(groups: list[list[Agent]], index: int, agent: Agent) -> int:
    """Locate a member in a flattened sequence of possibly unequal groups."""
    for group_id, group in enumerate(groups):
        if index < len(group):
            group[index] = agent
            return group_id
        index -= len(group)
    raise RuntimeError("Native groups no longer match the flat population")


def replace_group_member(opt: m.Optimizer, index: int, agent: Agent) -> None:
    """Update the recipient's native role before overwriting the flat slot."""
    cls = type(opt)
    if cls in (
        m.COA.OriginalCOA,
        m.EHO.OriginalEHO,
        m.HGSO.OriginalHGSO,
        m.BSO.ImprovedBSO,
        m.BSO.OriginalBSO,
    ):
        group_id = _replace(opt.pop_group, index, agent)
        if cls in (m.BSO.ImprovedBSO, m.BSO.OriginalBSO):
            opt.centers[group_id], _ = opt.get_best_agent(
                opt.pop_group[group_id], opt.problem.minmax
            )
        elif cls is m.HGSO.OriginalHGSO:
            opt.p_best[group_id], _ = opt.get_best_agent(
                opt.pop_group[group_id], opt.problem.minmax
            )
    elif cls is m.SMO.DevSMO:
        group_id = _replace(opt.groups, index, agent)
        opt.local_leaders[group_id], _ = opt.get_best_agent(
            opt.groups[group_id], opt.problem.minmax
        )
        opt.local_limit_counts[group_id] = 0
    elif cls is m.FLA.OriginalFLA:
        _replace([opt.pop1, opt.pop2], index, agent)
        opt.best1, _ = opt.get_best_agent(opt.pop1, opt.problem.minmax)
        opt.best2, _ = opt.get_best_agent(opt.pop2, opt.problem.minmax)
        leader, _ = opt.get_best_agent([opt.best1, opt.best2], opt.problem.minmax)
        opt.fsss = leader.target.fitness
    elif cls is m.THRO.OriginalTHRO:
        _replace([opt.pop_tianji, opt.pop_king], index, agent)
    elif cls is m.TLO.ImprovedTLO:
        # Initialization assigns teachers and students in a shuffled order.
        resident = opt.pop[index]
        for team in [opt.teachers, *opt.teams]:
            for j, current in enumerate(team):
                if current is resident:
                    team[j] = agent
                    return
        raise RuntimeError("Missing teacher or student in the native team assignment")
    elif cls is m.BCO.OriginalBCO:
        opt.pop_local[index] = agent.copy()
    # Sailfish exchange only the primary population. Sardines evolve independently.


def _locate(groups: list[list[Agent]], old: Agent, agent: Agent) -> bool:
    """Prefer native identity. ICA also copies individuals at initialization."""
    for group in groups:
        for j, member in enumerate(group):
            if member is old:
                group[j] = agent
                return True
    for group in groups:
        for j, member in enumerate(group):
            if member.target.fitness == old.target.fitness and np.array_equal(
                member.solution, old.solution
            ):
                group[j] = agent
                return True
    return False


def refresh_population(opt: m.Optimizer, i: int, old: Agent, agent: Agent) -> None:
    """Repair references after a public slot changes ownership."""
    cls = type(opt)
    if cls in (m.WCA.OriginalWCA, m.ICA.OriginalICA):
        groups = (
            [opt.pop_best, *opt.streams.values()]
            if cls is m.WCA.OriginalWCA
            else [opt.pop_empires, *opt.empires.values()]
        )
        if not _locate(groups, old, agent):
            raise RuntimeError("No matching individual in the native hierarchy")
    elif cls is m.SSpiderO.OriginalSSpiderO:
        groups = [opt.pop_females, opt.pop_males]
        # After survival the flat list may contain children outside the parental lists.
        if not _locate(groups, old, agent):
            _replace(groups, i, agent)
        opt.recalculate_weights__(opt.pop)
    elif cls is m.TPO.DevTPO:
        leaves = opt.pop_total[i]
        _, leader = opt.get_best_agent(leaves, opt.problem.minmax)
        leaves[leader] = agent
        opt.pop[i], _ = opt.get_best_agent(leaves, opt.problem.minmax)
        if (
            np.array_equal(opt.pop[i].solution, agent.solution)
            and opt.pop[i].target.fitness == agent.target.fitness
        ):
            opt.pop[i] = agent
    elif cls is m.CLCO.OriginalCLCO:
        if opt.compare_target(agent.target, opt.center.target, opt.problem.minmax):
            opt.center = agent.copy()
            opt.stall = 0
    elif cls in (m.SARO.OriginalSARO, m.SARO.DevSARO):
        if i < opt.pop_size:
            opt.dyn_USN[i] = 0
    elif cls is m.DO.OriginalDO:
        # Delta is itself a scored position. Reuse the measured migrant.
        opt.pop_delta[i] = agent.copy()
    elif cls in (m.CRO.OriginalCRO, m.CRO.OCRO):
        if not opt.occupied_list[i]:
            opt.occupied_list[i] = 1
            opt.occupied_idx_list = np.append(opt.occupied_idx_list, i)
    elif cls is m.HCO.OriginalHCO:
        opt.pop_p[i] = agent.copy()
        opt.vec[i] = opt.generator.uniform(opt.problem.lb, opt.problem.ub)
