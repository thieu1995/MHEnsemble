"""Measure actual startup costs and exchange between native hierarchies."""

from mealpy import CLCO, ICA, TPO, WCA, FloatVar

from mhensemble import CooperativeEnsemble
from mhensemble.adapters import MealpyStepAdapter, capabilities


def main():
    problem = dict(
        bounds=FloatVar((-3.0,) * 5, (3.0,) * 5),
        obj_func=lambda x: x @ x,
        minmax="min",
        log_to=None,
    )
    optimizers = [
        TPO.DevTPO(10, 12),
        CLCO.OriginalCLCO(10, 12),
        WCA.OriginalWCA(10, 12),
        ICA.OriginalICA(10, 12, empire_count=3),
    ]
    for opt in optimizers:
        print(
            type(opt).__name__,
            MealpyStepAdapter(opt).initialization_cost,
            "initial calls, accepts starts",
            capabilities(opt).restart_transfer,
        )
    result = CooperativeEnsemble(
        optimizers, max_evaluations=630, migration_interval=1, seed=24
    ).solve(problem)
    print(result.summary(), result.optimizer_evaluations)


if __name__ == "__main__":
    main()
