# MHEnsemble

**MHEnsemble: A Unified Python Framework for Ensemble, Cooperative, and Hybrid Metaheuristic Optimization**

MHEnsemble coordinates single-objective searches with [MEALPY](https://pypi.org/project/mealpy/3.2.0/). Use a portfolio when a single optimizer is hard to choose, transfer promising solutions between stages, or test whether cooperation is worth its cost. Every strategy shares one objective-call budget and keeps the best completed evaluation.

## Installation

Use Python 3.10 or later. In a virtual environment, install the library with

```sh
python -m pip install mhensemble
```

For reproducible experiments with this release, pin `mhensemble==0.1.0`.
MEALPY 3.2.0 is pinned because stepping depends on its lifecycle. See
[compatibility](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/compatibility.rst) for the tested environments and optimizer registry.

| Goal | Command |
|---|---|
| Plot diagnostics and export tables | `python -m pip install 'mhensemble[visualization]'` |
| Train a scikit-learn selector | `python -m pip install 'mhensemble[ml]'` |
| Run benchmark suites | `python -m pip install 'mhensemble[benchmark]'` |
| Run all examples | `python -m pip install 'mhensemble[all]'` |
| Work on the source checkout | `python -m pip install -e '.[dev]'` |

[Start here](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/getting_started.rst) · [Examples by task](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/README.md) · [API](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/api.rst) · [Download the release and HTML manual](https://github.com/thieu1995/MHEnsemble/releases/tag/v0.1.0)

## Quick start

```python
import numpy as np
from mealpy import DE, PSO, FloatVar
from mhensemble import CooperativeEnsemble

problem = dict(
    bounds=FloatVar(lb=(-5.0,) * 5, ub=(5.0,) * 5),
    minmax="min",
    obj_func=lambda x: np.sum(x**2),
    log_to=None,
)
model = CooperativeEnsemble(
    optimizers=[PSO.OriginalPSO(epoch=100, pop_size=12), DE.OriginalDE(epoch=100, pop_size=14)],
    topology="ring",
    migration_interval=2,
    migration_size=2,
    max_evaluations=500,
    seed=42,
)
result = model.solve(problem)
print(result.summary(), result.solution, result.optimizer_evaluations)
```

Set `minmax="max"` for maximization. Each solve creates fresh optimizers and independent seeded streams. Pass a sequence, a name-to-instance mapping, zero-argument factories or dictionaries with `name`, `optimizer` and `params`. [Examples](https://github.com/thieu1995/MHEnsemble/tree/v0.1.0/examples/) include a [custom backend](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/13_custom_optimizer.py), [learned selection](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/12_learned_ensemble.py), [engineering design](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/20_engineering_optimization.py) and [twelve plots](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/18_visualization.py).

## Choosing a strategy

| Class | Coordination | Black-box mode | Stateful mode |
|---|---|---|---|
| IndependentEnsemble | Multi-start or mixed search, optional threads | black_box | stateful |
| WeightedEnsemble | Combine incumbents after optional parallel searches | black_box | stateful |
| SequentialEnsemble | Chained starts and stage budgets | black_box | stateful |
| StackingEnsemble | Refine [parallel base searches](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/55_parallel_levels.py) using elites, an archive, simplex weights or blocks | black_box | stateful |
| CooperativeEnsemble | Exchange populations or archive elites at shared or local boundaries | restart | stateful |
| IslandEnsemble | [Parallel islands](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/56_parallel_islands.py) on directed or undirected graphs | restart | stateful |
| AdaptiveEnsemble | Reallocate intervals from measured progress | restart | stateful |
| BanditEnsemble | Select an arm with bounded rewards | restart | stateful |
| LearnedEnsemble | Select with an offline regressor | restart | stateful |

Set `execution_mode` explicitly when changing modes. Stateful operation continues one live instance per search. Independent, weighted, sequential and stacking runs default to `black_box` and can also [step each stage](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/52_stateful_stages.py). Repeated sequential stages always start fresh. See the [verified class registry](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/compatibility.rst) for the exact MEALPY classes and [runnable portfolios](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/portfolios.rst) for family-specific examples. Inspect an instance with `mhensemble.adapters.capabilities(optimizer)` or import `STATEFUL_CLASSES` from `mhensemble.adapters`. MEALPY 3.2.0's `GWO.DS_GWO` inherits an empty evolution method and is rejected before optimization. Restarting transfers positions into a fresh solve and evaluates starts again. DevTPO, OriginalCLCO and OriginalPSS need [explicit transfer after native initialization](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/57_native_transfers.py).

Cooperative and island searches support [persistent worker processes](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/59_process_islands.py). Set `parallel_backend="process"` and `n_jobs=2` in a guarded Python script with an importable objective. Each stateful island stays on its assigned worker. The parent grants every objective call, including migrant re-evaluations. Threads remain the default.

Set `migration_mode="asynchronous"` for [exchange at local boundaries](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/60_async_migration.py) with threads or processes. Faster islands can continue while others are still evolving. Each edge retains the latest waiting snapshot. Inspect `result.metadata["asynchronous"]` for delivery counts. With concurrent workers, arrival order and results may vary at a fixed seed. Set [`async_order="deterministic"`](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/64_reproducible_async.py) with a fixed seed and no time limit for reproducible migration, convergence and credits. To reproduce a latency-driven run, [record and replay its publication schedule](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/65_replay_async.py). Each replay uses a fresh evaluation budget. Synchronous migration remains the default.

The registry covers **398 exact classes** in MEALPY 3.2.0. This count includes variants. Tests compare every objective call against seeded native runs in both directions and check two-way migration with a DE island for real-valued cases. ACO and BSPGA have separate native and homogeneous island tests on permutations and binary strings. Use `mhensemble.adapters.STATEFUL_BY_NAME` to look up qualified names such as `GWO.OGWO` and `PSO.CL_PSO`. The [Python example](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/38_registered_names.py) and [benchmark configuration](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/benchmarks/registry.json) use the same names.

## From a first solve to an experiment

Follow the [decay-curve tutorial](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/curve_fitting.rst) to estimate three
parameters with different bounds. The [complete example](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/68_curve_fitting.py)
compares independent and cooperative searches under the same call limit.
It records training loss, checks the objective count independently, computes
held-out error and saves full JSON histories. The example uses simulated
data so you can run it offline.

For new problems, start with an independent baseline, record the seed,
and inspect `result.nfe` before comparing methods. Use
`result.save("run.json")` for the full record or
`result.plot_convergence(path="curve.svg")` for a figure. Comparisons across
algorithms should use cumulative objective calls because epochs can differ in cost.

## Measurement and research

For tasks with distinct objectives, the separate [multitask example](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/49_multitask.py) runs `MFEA.OriginalMFEA` and `MFEA.OriginalMFEAII` with one budget and an incumbent per task. Use `MealpyMultitaskStepAdapter` from `mhensemble.adapters`. These two classes are outside the single-objective registry.

Initial populations, probes, refinement, restarted populations and new combinations all consume calls. Stateful exchange reuses an evaluated target within a run unless re-evaluation is requested. Exhaustion can interrupt an epoch. Inspect `result.nfe`, `termination_reason`, `optimizer_contributions`, `history` and `metadata`. Configured epochs or time limits may terminate search before the cap.

A standalone MEALPY step adapter can [finish interrupted initialization](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/67_resume_initialization.py) and [resume a partial epoch](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/62_resume_epoch.py) under a larger cumulative call limit. Previously measured trials are verified in order and reused without repeating objective calls.

All nine ensembles support [JSON checkpoints](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/checkpoints.rst) in deterministic single-worker runs. Set `checkpoint_path`, `objective_id` and `pause_after` in `solve`, then use [model.resume](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/63_ensemble_checkpoint.py) with the same configuration and final budget. Cooperative and island runs can also [checkpoint concurrent threads and processes](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/66_parallel_checkpoint.py) in deterministic or replayed asynchronous order.

[Research notes](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/research.rst) connect the design to ensemble search, heterogeneous islands, online portfolios and trajectory-based algorithm selection. These coordination policies are MHEnsemble implementations inspired by those ideas. No performance advantage is assumed.

## Local verification

Run these commands from a checkout with the development dependencies installed.

```sh
python -m pytest --cov=mhensemble --cov-report=term-missing
python examples/01_quickstart.py
python examples/50_registry_audit.py
python examples/59_process_islands.py
python examples/60_async_migration.py
python examples/61_worker_budget_audit.py
python -m benchmarks.run --config benchmarks/smoke.json
python -m benchmarks.run --config benchmarks/registry.json
python -m benchmarks.run --config benchmarks/strategies.json
python -m sphinx -W -b html docs docs/_build/html
python -m build
python -m twine check --strict dist/*
```

Read the [guide](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/index.rst), [benchmark protocol](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/benchmarks/README.md) and [contribution guide](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/CONTRIBUTING.md). Cite the software version with [CITATION.cff](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/CITATION.cff) and credit the optimizers and benchmark suites used in your work.

[MIT license](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/LICENSE) © 2026 Nguyen Van Thieu.
