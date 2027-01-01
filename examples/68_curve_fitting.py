"""Compare independent and cooperative searches on a reproducible decay fit.

Run with Python 3.10+ and the core package. Set MHE_BUDGET to change the
per-method call limit or MHE_OUTPUT to choose a new experiment directory.
"""

import os
from pathlib import Path

import numpy as np
from mealpy import DE, PSO, FloatVar

from mhensemble import CooperativeEnsemble, IndependentEnsemble


def predict(theta: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Return a decaying signal with a constant background level."""
    amplitude, rate, background = theta
    return amplitude * np.exp(-rate * time) + background


def observations() -> tuple[np.ndarray, np.ndarray]:
    """Draw measurement noise once, independently of optimizer seeds."""
    time = np.linspace(0.0, 8.0, 80)
    signal = predict(np.array([3.2, 0.8, 0.35]), time)
    noise = np.random.default_rng(2027).normal(0.0, 0.04, size=time.shape)
    return time, signal + noise


def compare(output: Path, budget: int = 480, seed: int = 42) -> dict:
    """Use equal call limits, save full run records and score held-out times."""
    if budget < 2:
        raise ValueError("Allocate at least one evaluation to each optimizer")
    output.mkdir(parents=True, exist_ok=True)
    time, values = observations()
    test = np.arange(len(time)) % 4 == 0
    models = {
        "swarm": PSO.OriginalPSO(epoch=500, pop_size=12),
        "de": DE.OriginalDE(epoch=500, pop_size=12),
    }
    settings = dict(optimizers=models, execution_mode="stateful", seed=seed, max_evaluations=budget)
    methods = {
        "independent": IndependentEnsemble(**settings, redistribute=False),
        "cooperative": CooperativeEnsemble(
            **settings,
            topology="ring",
            migration_interval=2,
            migration_size=2,
            island_budgets=[(budget + 1) // 2, budget // 2],
        ),
    }
    scores = {}
    for name, method in methods.items():
        measured = []

        def loss(theta, log=measured):
            residuals = predict(theta, time[~test]) - values[~test]
            mse = float(np.mean(residuals**2))
            log.append(mse)
            return mse

        problem = dict(
            bounds=FloatVar(lb=(0.0, 0.01, -1.0), ub=(6.0, 3.0, 2.0), name="curve"),
            minmax="min",
            obj_func=loss,
            log_to=None,
        )
        result = method.solve(problem)
        assert result.nfe == len(measured) == sum(result.optimizer_evaluations.values()) <= budget
        assert result.fitness == min(measured)

        # The test score is a separate diagnostic and never enters the search.
        errors = predict(result.solution, time[test]) - values[test]
        test_rmse = float(np.sqrt(np.mean(errors**2)))
        result.save(output / f"{name}-{seed}.json")
        scores[name] = dict(
            train_rmse=float(np.sqrt(result.fitness)),
            test_rmse=test_rmse,
            nfe=result.nfe,
            migrations=len(result.migration_history),
        )
    return scores


if __name__ == "__main__":
    directory = Path(os.getenv("MHE_OUTPUT", "example-output/decay"))
    for name, row in compare(directory, int(os.getenv("MHE_BUDGET", "480"))).items():
        print(name, row)
