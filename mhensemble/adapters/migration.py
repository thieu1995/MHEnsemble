"""Adapt incoming evaluated positions to native optimizer state."""

import mealpy as m
import numpy as np
from mealpy.utils.agent import Agent
from mealpy.utils.target import Target

from ..core.archive import Candidate
from .registry import PARTICLE_SWARMS


def install_migrant(opt: m.Optimizer, i: int, p: Candidate) -> Agent:
    """Create fresh individual memory and keep population-wide learning intact."""
    agent = opt.generate_empty_agent(p.solution.copy())
    agent.target = Target(p.fitness)
    if type(opt) in PARTICLE_SWARMS or type(opt) is m.GMO.OriginalGMO:
        agent.local_solution = agent.solution.copy()
        agent.local_target = agent.target.copy()
        if type(opt) is m.PSO.CL_PSO:
            opt.flags[i] = 0
        elif type(opt) is m.PSO.P_PSO:
            opt.dyn_delta_list[i] = opt.generator.uniform(0, 2 * np.pi)
        elif type(opt) is m.PSO.C_PSO:
            # Enclose a possible new guide before the next bound contraction.
            opt.dyn_lb = np.minimum(opt.dyn_lb, agent.solution)
            opt.dyn_ub = np.maximum(opt.dyn_ub, agent.solution)
    if type(opt) is m.ES.CMA_ES:
        # The next native trial uses the stored step, not the position.
        agent.step = np.divide(
            agent.solution - opt.x_mean,
            opt.sigma,
            out=np.zeros_like(opt.x_mean),
            where=opt.sigma != 0,
        )
    if type(opt) is m.ABC.OriginalABC:
        opt.trials[i] = 0
    opt.pop[i] = agent
    if type(opt) is m.AAA.OriginalAAA:
        opt.starvation[i] = 0
        fitness = np.array([a.target.fitness for a in opt.pop])
        initial = opt.calculate_greatness(np.ones(len(opt.pop)), fitness, opt.problem.minmax)
        opt.alg_size_matrix[i] = initial[i]
    if type(opt) is m.GWO.OriginalGWO:
        # Native GWO maintains a historical three-leader pool.
        _, opt.leaders, _ = opt.get_special_agents(
            [*opt.leaders, agent], n_best=3, minmax=opt.problem.minmax
        )
    if type(opt) is m.WarSO.OriginalWarSO:
        opt.wl[i] = 2
        opt.wg[i] = 0
    if type(opt) is m.DRA.OriginalDRA:
        # Keep community membership and reelect its representative.
        opt.update_missionaries()
    if type(opt) is m.WDO.OriginalWDO:
        opt.dyn_list_velocity[i] = opt.max_v * opt.generator.uniform(opt.problem.lb, opt.problem.ub)
    if type(opt) is m.KOA.OriginalKOA:
        opt.orbital[i] = opt.generator.random()
        opt.period[i] = abs(opt.generator.standard_normal())
        opt.velocities[i] = 0
    if type(opt) in (m.SA.OriginalSA, m.SA.GaussianSA):
        # Slot zero records the historical guide, slot one drives the chain.
        if i == 1 or opt.compare_target(agent.target, opt.agent_current.target, opt.problem.minmax):
            opt.agent_current = agent
    if type(opt) in (m.TWO.OriginalTWO, m.TWO.LevyTWO, m.TWO.OppoTWO, m.TWO.EnhancedTWO):
        opt.update_weight__(opt.pop)
    return agent
