"""Save headless diagnostics and release figure resources."""

import os
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from mealpy import DE, PSO, FloatVar

from mhensemble import BanditEnsemble, IslandEnsemble
from mhensemble import visualization as viz


def main():
    budget = int(os.environ.get("MHE_BUDGET", "360"))
    problem = dict(
        bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
        minmax="min",
        obj_func=lambda x: np.sum(x**2),
        log_to=None,
    )
    models = [PSO.OriginalPSO(epoch=500, pop_size=12), DE.OriginalDE(epoch=500, pop_size=14)]
    out = Path("example-output")
    out.mkdir(exist_ok=True)
    a = IslandEnsemble(models, migration_interval=2, max_evaluations=budget, seed=4).solve(problem)
    b = BanditEnsemble(models, selection_interval=25, max_evaluations=budget, seed=4).solve(problem)
    runs = {"Island": a, "Bandit": b}
    for plot, data in [
        (viz.plot_convergence, a),
        (viz.plot_individual, a),
        (viz.plot_comparison, runs),
        (viz.plot_contributions, a),
        (viz.plot_allocation, a),
        (viz.plot_diversity, a),
        (viz.plot_migration, a),
        (viz.plot_topology, a),
        (viz.plot_selection, b),
        (viz.plot_rewards, b),
        (viz.plot_fitness, runs),
        (viz.plot_runtime, runs),
    ]:
        fig, _ = plot(data, path=out / (plot.__name__ + ".png"))
        plt.close(fig)
    print(a.summary(), b.summary())


if __name__ == "__main__":
    main()
