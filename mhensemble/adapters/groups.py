"""Synchronize flat migration slots with native nested populations."""

import mealpy as m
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
