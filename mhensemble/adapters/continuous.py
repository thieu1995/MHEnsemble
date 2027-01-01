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


def add_measurement(opt: m.Optimizer, i: int, agent: Agent) -> None:
    """Import a real observation without charging for a surrogate prediction."""
    cls = type(opt)
    if cls is m.NelderMead.OriginalNelderMead:
        return  # The sorted public population is the entire simplex.
    opt.archive.append(agent)
    if cls is m.SACCEAMII.OriginalSACCEAMII:
        # Native group models use projections of measured full-vector samples.
        for database in opt.databases:
            database.append(agent)
    elif cls is m.SAMSO.OriginalSAMSO:
        # Archive rank need not identify a live particle after the first refresh.
        slot = (
            i if i < opt.swarm_size else opt.get_worst_agent(opt.particles, opt.problem.minmax)[1]
        )
        opt.particles[slot] = agent
        opt.velocity[slot] = 0
    elif cls is m.SACOSO.OriginalSACOSO:
        x = opt._encode(agent.solution)
        value = opt.sign * agent.target.fitness
        if i < opt.n_fes:
            opt.fes[i] = opt.personal[i] = opt.previous[i] = x
            opt.values[i] = opt.personal_values[i] = opt.previous_values[i] = value
            opt.velocity[i] = 0
            if value < opt.fes_best[1]:
                opt.fes_best = x.copy(), value
        else:
            j = i - opt.n_fes
            opt.social[j] = x
            opt.social_values[j] = value
            opt.delta[j] = 0
            if value < opt.social_best[1]:
                opt.social_best = x.copy(), value


def update_model(opt: m.Optimizer, agent: Agent) -> None:
    """Attach the observation to the data used to generate the next batch."""
    cls = type(opt)
    if cls is m.ASGA.OriginalASGA:
        opt.archive.append(agent)
    elif cls is m.LaMCTS.OriginalLaMCTS:
        opt.archive = np.vstack([opt.archive, agent.solution])
        opt.costs = np.append(opt.costs, opt._cost(agent))
    elif cls is m.LEP.OriginalLEP:
        agent.scale = np.full(opt.dim, opt.sigma)
    elif cls in (m.DCEM.OriginalDCEM, m.DSCEM.OriginalDSCEM, m.MRAS.OriginalMRAS):
        if opt._cost(agent) < opt._cost(opt._record):
            opt.mean = agent.solution.copy()


def move_local_search(opt: m.Optimizer, agent: Agent) -> None:
    """Move the chain while keeping time, temperature and scale schedules."""
    cls = type(opt)
    if cls is m.Adam.OriginalAdam:
        opt.m.fill(0)
        opt.v.fill(0)
    elif cls is m.RMSProp.OriginalRMSProp:
        opt.v.fill(0)
    elif cls is m.FRCG.OriginalFRCG:
        opt.previous_squared = 0.0
        opt.previous_direction = np.zeros(opt.problem.n_dims)
    elif cls is m.BFGS.OriginalBFGS:
        opt.previous_x = None
        opt.previous_gradient = None
        opt.hessian = np.eye(opt.problem.n_dims)
    elif cls is m.SQP.OriginalSQP:
        opt.hessian = np.eye(opt.problem.n_dims)
    elif cls is m.SRS.OriginalSRS:
        opt.center = agent.solution.copy()
    elif cls is m.ESA.OriginalESA:
        opt.low = min(opt.low, opt._cost(agent))
