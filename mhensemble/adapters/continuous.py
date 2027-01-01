"""Migration into native real-valued subspaces and search distributions."""

import mealpy as m
import numpy as np
from mealpy.utils.agent import Agent


def coevolution(opt: m.Optimizer, i: int, agent: Agent) -> None:
    """Replace component memories without assigning fictitious partial costs."""
    cls, x = type(opt), agent.solution
    if cls in (m.CPSO.OriginalCPSO, m.CCPSO2.OriginalCCPSO2):
        opt.positions[i] = x
        if cls is m.CPSO.OriginalCPSO:
            opt.velocity[i] = 0
            opt.personal[i] = x
            opt.costs[i] = np.inf
        elif opt.width is not None:
            opt.personal[i] = x
            opt.costs[:, i] = np.inf
    elif cls in (m.SPSOL.OriginalSPSOL, m.IPSO.OriginalIPSO, m.GPSO.OriginalGPSO):
        opt.velocity[i].fill(0)
        opt.personal[i] = agent
        if cls is m.GPSO.OriginalGPSO:
            opt.leader = opt.get_best_agent(opt.personal, opt.problem.minmax)[0].solution.copy()
    elif cls is m.COEA.OriginalCOEA:
        opt.genes[:, i] = x
        opt.rates[:, i] = 0.5
    elif cls in (m.COCMA.OriginalCOCMA, m.HCC.OriginalHCC):
        if cls is m.HCC.OriginalHCC:
            opt.upper[i] = agent
        if opt._cost(agent) < opt._cost(opt._record):
            for section, model in opt.blocks:
                model.mean = x[section].copy()
            if cls is m.HCC.OriginalHCC:
                opt.mean = x.copy()


def translate_distribution(opt: m.Optimizer, agent: Agent) -> None:
    """Move the next sampling centre only for a strict new incumbent.

    A (1+1) strategy samples relative to its sole agent. Its ancestry is
    invalid once this parent is replaced, even for a non-improving transfer.
    """
    if type(opt) in (
        m.OPOA2010.OriginalOPOA2010,
        m.OPOA2015.OriginalOPOA2015,
        m.OPOC2006.OriginalOPOC2006,
        m.OPOC2009.OriginalOPOC2009,
    ):
        opt.ancestors.clear()
    elif type(opt) is not m.RES.OriginalRES and opt._cost(agent) < opt._cost(opt._record):
        opt.mean = agent.solution.copy()
