# MHEnsemble

**A Unified Python Framework for Ensemble, Cooperative, and Hybrid Metaheuristic Optimization**

Combine [MEALPY](https://pypi.org/project/mealpy/3.2.0/) optimizers to minimize or maximize a single objective. Give them a shared evaluation budget and choose how they work together. Every ensemble returns the best solution it actually evaluated, along with its fitness and the cost of finding it.

[Quick start](#quick-start) · [Choose a strategy](#choose-a-strategy) · [Examples by task](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/README.md) · [Download the HTML guide](https://github.com/thieu1995/MHEnsemble/releases/download/v0.1.0/mhensemble-0.1.0-docs.zip)

## Install

Use Python 3.10 or later. Installing MHEnsemble also installs NumPy and MEALPY 3.2.0.

```sh
python -m pip install mhensemble
```

| If you want to… | Install |
|---|---|
| Plot convergence or export a table | `python -m pip install "mhensemble[visualization]"` |
| Train an optimizer selector | `python -m pip install "mhensemble[ml]"` |
| Use OPFUNU or ENOPPY problems | `python -m pip install "mhensemble[benchmark]"` |
| Run every example | `python -m pip install "mhensemble[all]"` |

## Quick start

Suppose you want to find four parameters that minimize the squared distance to a target. In this example the target is known, so you can check how close the solution gets. Replace `objective` with your own simulation or loss function when you are ready.

```python
import numpy as np
from mealpy import DE, PSO, FloatVar
from mhensemble import CooperativeEnsemble

target = np.array([1.5, -2.0, 0.5, 3.0])


def objective(x):
    return np.sum((x - target) ** 2)


problem = {
    "bounds": FloatVar(lb=(-5.0,) * 4, ub=(5.0,) * 4, name="x"),
    "minmax": "min",
    "obj_func": objective,
    "log_to": None,
}

optimizers = [
    PSO.OriginalPSO(epoch=100, pop_size=12),
    DE.OriginalDE(epoch=100, pop_size=12),
]

model = CooperativeEnsemble(
    optimizers=optimizers,
    topology="ring",
    migration_interval=2,
    migration_size=2,
    max_evaluations=600,
    seed=42,
)
result = model.solve(problem)

print("Best parameters", result.solution)
print("Squared error", result.fitness)
print("Objective calls", result.nfe)
print("Calls per optimizer", result.optimizer_evaluations)
```

Here is one run with the settings above. Numerical results can vary across environments.

```text
Best parameters [ 1.50089061 -1.99631296  0.49620288  2.99691477]
Squared error 3.8324245416819775e-05
Objective calls 600
Calls per optimizer {'OriginalPSO': 300, 'OriginalDE': 300}
```

Particle swarm optimization (PSO) and differential evolution (DE) each maintain a population of 12 solutions. Every two epochs they can exchange up to two candidates per direction. The **600 calls are shared** across both optimizers, including initialization. A squared error of zero means an exact match.

For maximization, set `"minmax": "max"` and return the score you want to maximize. For different variable ranges, supply one lower and upper bound per coordinate.

## Choose a strategy

| What do you want to do? | Class |
|---|---|
| Run several searches and keep the best answer | [IndependentEnsemble](#independent-searches) |
| Combine several good solutions into a new candidate | [WeightedEnsemble](#weighted-combination) |
| Pass promising solutions to the next optimizer | [SequentialEnsemble](#sequential-search) |
| Give a final optimizer a pool of strong starting points | [StackingEnsemble](#stacking-and-refinement) |
| Share promising candidates while optimizers run | [CooperativeEnsemble](#quick-start) |
| Control which populations can exchange candidates | [IslandEnsemble](#islands-and-migration) |
| Give more calls to optimizers making progress | [AdaptiveEnsemble](#adaptive-allocation) |
| Choose one optimizer for the next search interval | [BanditEnsemble](#bandit-selection) |
| Predict which optimizer to run using earlier experiments | [LearnedEnsemble](#learned-selection) |

The examples below reuse `problem`, `optimizers`, and `np` from the quick start. Run any one after the quick start. Each `solve()` starts a fresh search, so you can reuse the optimizer configurations safely.

### Independent searches

Use this as a baseline to see what each optimizer finds on its own. The 2:1 ratio gives PSO 400 calls and DE 200 when both use their full allocations.

```python
from mhensemble import IndependentEnsemble

independent = IndependentEnsemble(
    optimizers={"swarm": optimizers[0], "de": optimizers[1]},
    allocation="weighted",
    budget_ratios=[2, 1],
    max_evaluations=600,
    seed=42,
)
baseline = independent.solve(problem)
print(baseline.fitness, baseline.optimizer_evaluations)
```

### Weighted combination

For continuous parameters, form a weighted mean of the two best vectors. Rank weighting gives the better solution more influence. The ensemble evaluates the mean and keeps the best solution seen, even when the mean performs poorly.

```python
from mhensemble import WeightedEnsemble

weighted = WeightedEnsemble(
    optimizers=optimizers,
    weighting="rank",
    aggregation="mean",
    max_evaluations=600,
    seed=42,
)
combined = weighted.solve(problem)
print(combined.fitness, combined.history.aggregations)
```

### Sequential search

Run PSO first, then pass its four strongest candidates to DE. Changing the order changes which optimizer explores first and which one refines the result.

```python
from mhensemble import SequentialEnsemble

chain = SequentialEnsemble(
    optimizers=optimizers,
    transfer="top_k",
    top_k=4,
    max_evaluations=600,
    seed=42,
)
refined = chain.solve(problem)
print(refined.solution, refined.allocation_history)
```

### Stacking and refinement

Spend 70% of the budget on PSO and DE. Seed a grey wolf optimizer with the best candidates from both searches and use the remaining budget to refine them.

```python
from mealpy import GWO
from mhensemble import StackingEnsemble

stack = StackingEnsemble(
    base_optimizers=optimizers,
    final_optimizer=GWO.OriginalGWO(epoch=100, pop_size=12),
    stacking_strategy="elite_population",
    top_k=6,
    base_budget_ratio=0.7,
    max_evaluations=600,
    seed=42,
)
stacked = stack.solve(problem)
print(stacked.fitness, stacked.optimizer_evaluations)
```

You can also [optimize the mixture weights](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/06_stacking_weights.py) or [combine blocks of variables](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/07_stacking_blocks.py).

### Islands and migration

A directed ring gives each island one neighbor to send candidates to. Here, three populations share two workers. With `async_order="deterministic"`, the islands share results in a fixed order. Keep the objective deterministic and reuse the seed and worker count to repeat the exchange sequence.

```python
from mealpy import GWO
from mhensemble import IslandEnsemble

islands = IslandEnsemble(
    optimizers=[*optimizers, GWO.OriginalGWO(epoch=100, pop_size=16)],
    topology="ring",
    migration_interval=2,
    migration_size=1,
    migration_mode="asynchronous",
    async_order="deterministic",
    n_jobs=2,
    max_evaluations=600,
    seed=42,
)
distributed = islands.solve(problem)
accepted = sum(event["accepted"] for event in distributed.migration_history)
print("Accepted migrants", accepted)
```

Threads are the default. For CPU-intensive Python objectives, see the [multiprocessing example](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/59_process_islands.py). For experiments driven by worker completion times, [record and replay a schedule](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/65_replay_async.py).

### Adaptive allocation

Give both optimizers a chance to explore. Then adjust how many evaluations each receives using the improvement per call.

```python
from mhensemble import AdaptiveEnsemble

adaptive = AdaptiveEnsemble(
    optimizers=optimizers,
    allocation="per_evaluation",
    warmup_budget=36,
    allocation_interval=60,
    min_allocation=6,
    max_evaluations=600,
    seed=42,
)
allocated = adaptive.solve(problem)
print(allocated.optimizer_evaluations)
```

### Bandit selection

Choose one optimizer at a time. Sliding-window UCB balances recent progress against uncertainty about less frequently selected optimizers.

```python
from mhensemble import BanditEnsemble

bandit = BanditEnsemble(
    optimizers=optimizers,
    policy="sliding_window_ucb",
    reward="relative",
    window=5,
    selection_interval=36,
    max_evaluations=600,
    seed=42,
)
selected = bandit.solve(problem)
print(selected.metadata["bandit"])
```

### Learned selection

Install `mhensemble[ml]` for this example. Train a regressor on three related problems, then use it on the original four-parameter problem. Each training row describes an optimizer before its next search interval. The label measures its subsequent improvement per call.

```python
from sklearn.ensemble import RandomForestRegressor
from mhensemble import LearnedEnsemble

selector = LearnedEnsemble(
    optimizers=optimizers,
    estimator=RandomForestRegressor(n_estimators=32, random_state=42),
    warmup_budget=36,
    selection_interval=36,
    max_evaluations=600,
    seed=42,
)

features, labels = [], []
training_calls = 0
for seed, shift in enumerate([-2.5, 0.0, 2.5]):
    training_problem = dict(problem, obj_func=lambda x, s=shift: np.sum((x - s) ** 2))
    X, y, calls = selector.set_params(seed=seed).collect_training_data(training_problem)
    features.append(X)
    labels.append(y)
    training_calls += calls

selector.fit(np.vstack(features), np.concatenate(labels))
prediction_run = selector.set_params(seed=42).solve(problem)
print("Training calls", training_calls)
print("Deployment calls", prediction_run.nfe)
print("Best fitness", prediction_run.fitness)
```

Keep the training cost separate when comparing this strategy with methods that learn during a single run. See the [full comparison](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/58_compare_selectors.py) for an experiment with multiple benchmark families.

## Choose how the optimizers run

| Strategies | Default `execution_mode` | Alternative | Parallel work |
|---|---|---|---|
| Independent, weighted, stacking | `"black_box"` | `"stateful"` | Base searches can use threads. |
| Sequential | `"black_box"` | `"stateful"` | Each stage waits for the previous one. |
| Cooperative, island | `"stateful"` | `"restart"` | Populations can use threads or processes. |
| Adaptive, bandit, learned | `"stateful"` | `"restart"` | Decisions run in sequence. |

In black-box mode, each search uses MEALPY's `solve()`. Stateful mode advances an optimizer one epoch at a time and retains its internal memory. Restart mode starts a fresh search from transferred positions. For example, a restarted PSO swarm starts with new velocities.

The [compatibility guide](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/compatibility.rst) lists 398 MEALPY classes and variants available in stateful mode. Check the encoding requirements before combining discrete or mixed variables. Arithmetic means and mixture weights assume continuous parameters.

The evaluation budget is a ceiling. A search can finish sooner if it reaches its epoch limit. Initialization, new aggregate candidates, refinement and any migrant re-evaluations all count toward `max_evaluations`. Use `result.nfe` to compare what different strategies actually spent.

## Read and save your results

Every strategy returns an `EnsembleResult`. Use `result` from the quick start or substitute the result of any example above.

| Field | How to use it |
|---|---|
| `solution`, `fitness` | Retrieve the best evaluated vector and its objective value. |
| `nfe`, `runtime`, `termination_reason` | Check the actual number of objective calls, elapsed seconds and reason for stopping. |
| `optimizer_evaluations` | See how the budget was divided among searches and any refinement or aggregation step. |
| `optimizer_contributions` | Inspect incumbent improvements, accepted migrants and allocation percentages. |
| `convergence`, `history` | Follow progress over objective calls and inspect coordination decisions. |
| `archive` | Retrieve other high-quality candidates for further study. |

```python
result.save("run.json")
result.save("optimizers.csv")
figure, axes = result.plot_convergence(path="convergence.svg")
```

The JSON file contains the full run record. The CSV contains one row per evaluation source. For additional figures, see [visualizing a run](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/18_visualization.py).

## Pause and resume an expensive run

Choose the final budget before starting. The quick-start model has a 600-call cap. Pause after 200 calls, then resume with the same model configuration, objective and identifier. Choose a new file path for each experiment.

```python
paused = model.solve(
    problem,
    checkpoint_path="search.json",
    objective_id="four-parameter-fit-v1",
    pause_after=200,
)
resumed = model.resume(problem, "search.json", objective_id="four-parameter-fit-v1")
print(resumed.metadata["checkpoint"])
```

`resumed.nfe` includes the earlier measurements. The objective is called only for new measurements. For a new Python session, recreate the same problem and model before calling `resume`. See the [checkpoint guide](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/checkpoints.rst) for periodic recovery, parallel execution and reproducibility requirements.

## More examples

- [Fit a decay curve](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/68_curve_fitting.py) with different bounds per parameter and evaluate on held-out observations.
- [Optimize a gear ratio](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/20_engineering_optimization.py) with integer decoding and ENOPPY.
- [Maximize a shifted objective](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/23_maximization.py) or work with [permutations and binary strings](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/48_discrete_islands.py).
- [Compare optimizer portfolios](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/24_optimizer_comparison.py) using the same objective and budget.

## Citation and license

For research, cite the version you used with [CITATION.cff](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/CITATION.cff) and credit the underlying optimizers and benchmark suites. MHEnsemble is available under the [MIT license](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/LICENSE).
