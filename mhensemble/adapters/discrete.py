"""Native state transfer for encoded tours and binary prefix trees."""

import mealpy as m
import numpy as np
from mealpy.utils.agent import Agent


def validate_encoding(opt: m.Optimizer, x: np.ndarray) -> None:
    """Reject malformed raw transfers before charging the objective."""
    if np.shape(x) != (opt.problem.n_dims,):
        raise ValueError("Expected one encoded vector of the problem dimension")
    if type(opt) is m.ACO.OriginalACO:
        if not np.array_equal(np.sort(x), np.arange(opt.problem.n_dims)):
            raise ValueError("ACO needs a permutation of encoded integer indices")
    elif not np.isin(x, [0, 1]).all():
        raise ValueError("BSPGA needs an encoded binary string")


def receive_discrete(opt: m.Optimizer, agent: Agent) -> None:
    """Retain native search memory and add an evaluated observation once."""
    x = agent.solution
    if type(opt) is m.ACO.OriginalACO:
        # An extra evaporation would advance the native generation clock.
        # Add a rank-based directed deposit, bounded even for signed costs.
        rank = 1 + sum(
            opt.compare_target(a.target, agent.target, opt.problem.minmax) for a in opt.pop
        )
        opt.pheromone[x, np.roll(x, -1)] += 1.0 / rank
        return

    # Mark the observation before the native collision-preserving insertion.
    # In MEALPY 3.2.0 this updates the prefix tree without calling generate_agent.
    key = np.packbits(x.astype(np.uint8)).tobytes()
    opt.visited.add(key)
    opt._insert(x, preserve=True)
    if opt.compare_target(agent.target, opt.best_target, opt.problem.minmax):
        node, depth = opt.tree, 0
        while node.children is not None:
            node = node.children[int(x[depth])]
            depth += 1
        opt.best_bits = x.copy()
        opt.best_depth = depth
        opt.best_target = agent.target.copy()
