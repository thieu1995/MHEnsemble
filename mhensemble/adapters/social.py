"""Recipient memories for indexed communities, heaps and social swarms."""

import mealpy as m
import numpy as np
from mealpy.utils.agent import Agent


def refresh_social(opt: m.Optimizer, i: int, agent: Agent) -> None:
    """Refresh dependencies of an already replaced native slot."""
    cls = type(opt)
    if cls is m.PO.OriginalPO:
        opt.pop_prev[i] = agent.copy()
        scores = np.array([a.target.fitness for a in opt.pop])
        opt.leaders_idx, opt.winners_idx = opt.get_leaders_and_winners(scores)
    elif cls is m.HBO.OriginalHBO:
        opt.heap = opt.heapifying__(opt.pop, opt.degree)
    elif cls is m.ILA.OriginalILA:
        opt.experts[i] = agent.solution
        opt.fitness[i] = agent.target.fitness
        opt.pop_prev[i] = agent.copy()
        opt.current_best = opt.get_best_agent(opt.pop, opt.problem.minmax)[0].copy()
    elif cls is m.AFT.OriginalAFT:
        opt.pop_best[i] = agent
    elif cls is m.CDDO.OriginalCDDO:
        opt.pop_local[i] = agent
        a, b = opt.generator.integers(0, opt.problem.n_dims, size=2)
        x, y = agent.solution[a], agent.solution[b]
        opt.list_gr[i] = y if x == 0 else x + y / x
    elif cls in (m.CHIO.OriginalCHIO, m.CHIO.DevCHIO):
        opt.age_list[i] = 0
        # Keep cohort membership to avoid depleting a required sampling pool.
    elif cls is m.CO.OriginalCO:
        opt.home[i] = agent.copy()
        opt.update_leader(agent)
        opt.update_prey()
    elif cls is m.ChameleonSA.OriginalChameleonSA:
        opt.pop_personal[i] = agent.copy()
        opt.velocities[i] = opt.prev_velocities[i] = 0
    elif cls is m.ChameleonSA.IChameleonSA:
        opt.pop_personal[i] = agent.copy()
        opt.V[i] = 0
    elif cls is m.DSO.OriginalDSO:
        opt.satiety[i] = 0
    elif cls in (m.GCO.OriginalGCO, m.GCO.DevGCO):
        opt.dyn_list_cell_counter[i] = 1
        opt.dyn_list_life_signal[i] = 70
    elif cls is m.GRSA.OriginalGRSA:
        opt.geodesic_x_p[i] = opt.prev_pop[i] = agent.solution
        opt.geodesic_f[i] = agent.target.fitness
    elif cls is m.TS.OriginalTS:
        opt.tabu_list[i] = tuple(agent.solution)
        if i == len(opt.pop) - 1 or opt.compare_target(
            agent.target, opt.g_best.target, opt.problem.minmax
        ):
            opt.x = agent.solution.copy()
    elif cls is m.PSS.OriginalPSS:
        opt.new_solution = opt.compare_target(agent.target, opt.g_best.target, opt.problem.minmax)
