"""Adapt incoming evaluated positions to native optimizer state."""

import mealpy as m
import numpy as np
from mealpy.utils.agent import Agent
from mealpy.utils.target import Target

from ..core.archive import Candidate
from .continuous import (
    add_measurement,
    coevolution,
    move_local_search,
    translate_distribution,
    update_model,
)
from .groups import refresh_population, replace_group_member
from .registry import (
    COEVOLUTION,
    DESIGN_SEARCHES,
    DISTRIBUTION_STRATEGIES,
    GROUPED_SEARCHES,
    LOCAL_TRAJECTORIES,
    MODEL_SEARCHES,
    PARTICLE_SWARMS,
    SOCIAL_SEARCHES,
    STRUCTURED_POPULATIONS,
)
from .social import refresh_social


def sort_recipients(opt: m.Optimizer, ordered: list[Agent] | None = None) -> None:
    """Maintain slot-aligned migration state when sorting native agents."""
    if ordered is None or type(opt) in (m.DBO.OriginalDBO, m.SARO.DevSARO, m.SARO.OriginalSARO):
        ordered, indices = opt.get_sorted_population(opt.pop, opt.problem.minmax)
        if type(opt) is m.DBO.OriginalDBO:
            opt._prev_positions = opt._prev_positions[indices]
        elif type(opt) in (m.SARO.DevSARO, m.SARO.OriginalSARO):
            counts = np.concatenate((opt.dyn_USN, np.zeros(opt.pop_size)))
            opt.dyn_USN = counts[indices[: opt.pop_size]]
    opt.pop = ordered
    if type(opt) is m.AEMNA.OriginalAEMNA:
        # Native streaming updates assume exact moments of the ranked elite.
        elite = opt._positions(opt.pop[: opt.count])
        opt.mean = elite.mean(axis=0)
        opt.cov = np.atleast_2d(np.cov(elite.T))


def _swarm_memory(opt: m.Optimizer, i: int, agent: Agent) -> None:
    """Reset slot-specific observations without an implicit objective call."""
    cls = type(opt)
    if cls is m.AHA.OriginalAHA:
        opt.visit_table[i] = 0
        opt.visit_table[i, i] = np.nan
        opt.update_visit_column(i)
    elif cls is m.AHO.OriginalAHO:
        opt.stagnation_counter[i] = 0
    elif cls is m.BA.DevBA:
        opt.dyn_list_velocity[i] = 0
    elif cls is m.WSO.OriginalWSO:
        opt.v[i] = 0
    elif cls is m.DBO.OriginalDBO:
        opt._prev_positions[i] = agent.solution
    elif cls in (m.DMOA.DevDMOA, m.DMOA.OriginalDMOA):
        opt.C[i] = 0
    elif cls is m.FDO.OriginalFDO:
        opt.pop_pace[i] = 0
    elif cls is m.MShOA.OriginalMShOA:
        opt.polarization[i] = opt.generator.integers(1, 4)
    elif cls is m.MShOA.DevMShOA:
        opt.pti[i] = round(1 + 2 * opt.generator.random())
    elif cls in (m.BSA.OriginalBSA, m.BFO.ABFO, m.SSpiderA.DevSSpiderA, m.SRSR.OriginalSRSR):
        # Only these audited hooks perform no auxiliary evaluations.
        opt._finalize_agent(agent)
    elif cls is m.ESOA.OriginalESOA:
        agent.local_target = agent.target.copy()
        agent.g = (
            np.sum(agent.weights * agent.solution) - opt.get_cost(agent.target)
        ) * agent.solution


def install_migrant(opt: m.Optimizer, i: int, p: Candidate) -> Agent:
    """Create fresh individual memory and keep population-wide learning intact."""
    agent = opt.generate_empty_agent(p.solution.copy())
    agent.target = Target(p.fitness)
    if type(opt) in PARTICLE_SWARMS or type(opt) in (
        m.GMO.OriginalGMO,
        m.SLO.ImprovedSLO,
        m.SLO.ModifiedSLO,
    ):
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
    _swarm_memory(opt, i, agent)
    if type(opt) is m.AGSK.OriginalAGSK:
        # Sample one new native learning rate without redrawing the rest.
        agent.knowledge_rate = (
            opt.generator.random()
            if opt.generator.random() < 0.5
            else opt.generator.integers(1, 21)
        )
    elif type(opt) is m.J2020.OriginalJ2020:
        opt._finalize_agent(agent)
    elif type(opt) is m.MA.OriginalMA:
        # Preserve the exact measured phenotype. Only offspring use this code.
        width = opt.problem.ub - opt.problem.lb
        ratio = np.divide(
            agent.solution - opt.problem.lb,
            width,
            out=np.zeros_like(width, dtype=float),
            where=width > 0,
        )
        bits = opt.bits_per_param
        values = np.rint(np.clip(ratio, 0, 1) * ((1 << bits) - 1)).astype(np.int64)
        agent.bitstring = "".join(format(value, f"0{bits}b") for value in values)
    if type(opt) in LOCAL_TRAJECTORIES:
        move_local_search(opt, agent)
    if type(opt) in MODEL_SEARCHES:
        update_model(opt, agent)
    if type(opt) in DESIGN_SEARCHES:
        add_measurement(opt, i, agent)
    if type(opt) in DISTRIBUTION_STRATEGIES:
        translate_distribution(opt, agent)
    if type(opt) in COEVOLUTION:
        coevolution(opt, i, agent)
    if type(opt) in GROUPED_SEARCHES:
        replace_group_member(opt, i, agent)
    previous = opt.pop[i]
    opt.pop[i] = agent
    if type(opt) in SOCIAL_SEARCHES:
        refresh_social(opt, i, agent)
    if type(opt) in STRUCTURED_POPULATIONS:
        refresh_population(opt, i, previous, agent)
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
