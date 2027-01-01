"""Initialize trees, ions and sampling grids before transferring measured starts."""

from mealpy import CLCO, DE, PSS, TPO, FloatVar

from mhensemble import IslandEnsemble, SequentialEnsemble

if __name__ == "__main__":
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4),
        minmax="min",
        obj_func=lambda x: x @ x,
        log_to=None,
    )
    models = [
        DE.OriginalDE(25, 12),
        TPO.DevTPO(25, 12),
        CLCO.OriginalCLCO(25, 12),
        PSS.OriginalPSS(25, 12),
    ]
    options = dict(native_transfer="inject", max_evaluations=720, seed=21)
    for ensemble in (
        SequentialEnsemble(models, execution_mode="stateful", transfer="top_k", **options),
        IslandEnsemble(
            models,
            execution_mode="restart",
            migration_interval=1,
            n_jobs=2,
            replacement="worst",
            **options,
        ),
    ):
        result = ensemble.solve(problem)
        print(result.metadata["execution_mode"], result.metadata["native_transfers"])
        print(result.nfe, result.fitness)
