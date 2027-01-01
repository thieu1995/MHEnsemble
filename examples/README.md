# MHEnsemble examples

[📖 Browse all examples in the guide](https://mhensemble.readthedocs.io/en/latest/examples.html) · [📦 PyPI](https://pypi.org/project/mhensemble/) · [🔎 API reference](https://mhensemble.readthedocs.io/en/latest/api.html)

Each entry in the online guide opens the full Python source in its chapter.
Use its `.py` link to save a single script. Install MHEnsemble with Python
3.10 or newer, then run the saved script from its directory.

```sh
python -m pip install "mhensemble[all]"
python 01_quickstart.py
```

If you already have the repository, run the scripts from the project root
with commands such as `python examples/68_curve_fitting.py`. The examples
use MEALPY 3.2.0. The core installation covers most scripts. Use the `ml` extra for 12
and 58, `visualization` for 18, and `benchmark` for 19 and 20.
The `all` extra includes all three. For headless figures set
`MPLBACKEND=Agg` before starting Python.

## Suggested paths

- **First experiment**. Run 01, 02 and 16. Compare `nfe` with the sum of
  `optimizer_evaluations`. A partial generation still contributes observations.
  Then follow the [curve-fitting tutorial](https://mhensemble.readthedocs.io/en/latest/curve_fitting.html) in 68.
- **Choosing a strategy**. Start from the independent baseline in 02. Use
  03 for one evaluated mixture, 04 for ordered stages or 05–07 to optimize
  the combined result. Compare on a common objective-call axis with 24–25.
- **Sharing populations**. Compare 08 and 09. Example 08 restarts from
  transferred positions. Example 09 preserves internal state. Inspect the
  source, destination, origin and acceptance fields of each migration.
- **Choosing the next optimizer**. Compare 10–12 and 58. Record training
  calls separately from deployment for the learned selector.
- **Reproducing parallel runs**. Use 59–61 to check worker accounting.
  Use 64 for deterministic publication or 65 to replay a real schedule.
  Example 66 recovers an interrupted experiment and counts only new calls
  after the checkpoint.
- **Extending the library**. Examples 13–15 and custom allocation below
  show how to implement a policy or adapter. Check the
  [extension guide](https://mhensemble.readthedocs.io/en/latest/extensions.html) before adding another backend.

## Runtime controls

Examples 01–25 read `MHE_BUDGET`. Keep their defaults for a quick check.
Examples 60, 64, 65 and 66 accept `MHE_BACKEND=process`. Use a file with
a guarded main entry point and importable objective for spawned workers.
Example 61 also accepts `MHE_WORKERS`. The examples write generated files
under `example-output/` or use temporary directories. Choose a separate
working directory to preserve previous output.

```sh
MHE_BUDGET=1200 python examples/25_complete_research_experiment.py
MHE_BACKEND=process python examples/66_parallel_checkpoint.py
```

PowerShell supports the same settings through `$env:MHE_BACKEND = "process"`.
Remove the variable or start a fresh shell before switching back to threads.
The time cost and worker process identifiers vary even with a fixed seed.

## Script index

### Portfolio strategies

| Script | What to inspect |
|---|---|
| [01_quickstart](01_quickstart.py) | Cooperate across a ring on a five-dimensional Sphere. |
| [02_independent_ensemble](02_independent_ensemble.py) | Allocate calls to explicitly named independent searches. |
| [03_weighted_ensemble](03_weighted_ensemble.py) | Evaluate a rank-weighted combination. |
| [04_sequential_ensemble](04_sequential_ensemble.py) | Chain two searches and revisit the first configuration. |
| [05_stacking_elite](05_stacking_elite.py) | Refine elite starts in the original decision space. |
| [06_stacking_weights](06_stacking_weights.py) | Optimize simplex weights with differential evolution. |
| [07_stacking_blocks](07_stacking_blocks.py) | Use separate mixtures on two reproducible random blocks. |
| [08_cooperative_ensemble](08_cooperative_ensemble.py) | Exchange archive elites between restarted searches. |
| [09_island_ensemble](09_island_ensemble.py) | Execute three islands with differing populations. |
| [10_adaptive_ensemble](10_adaptive_ensemble.py) | Reallocate using recent gain per call. |
| [11_bandit_ensemble](11_bandit_ensemble.py) | Monitor sliding-window upper confidence bounds. |
| [12_learned_ensemble](12_learned_ensemble.py) | Train a regressor only on separate benchmark trajectories. |

### Customization and measurement

| Script | What to inspect |
|---|---|
| [13_custom_optimizer](13_custom_optimizer.py) | Combine a user optimizer with MEALPY. |
| [14_custom_aggregation](14_custom_aggregation.py) | Clip an extrapolated candidate and evaluate it. |
| [15_custom_migration](15_custom_migration.py) | Select migrants and apply a user-defined acceptance rule. |
| [16_budget_management](16_budget_management.py) | Count the calls made during a partial generation. |
| [17_parallel_execution](17_parallel_execution.py) | Independent threads with a deterministic thread-safe objective. |
| [18_visualization](18_visualization.py) | Save headless diagnostics and release figure resources. |
| [19_opfunu_benchmark](19_opfunu_benchmark.py) | Use a shifted CEC 2014 instance from OPFUNU. |
| [20_engineering_optimization](20_engineering_optimization.py) | Evaluate ENOPPY gear ratio designs with integer decoding. |

### Experiment design

| Script | What to inspect |
|---|---|
| [21_homogeneous_ensemble](21_homogeneous_ensemble.py) | Multi-start optimization from independent random streams. |
| [22_heterogeneous_ensemble](22_heterogeneous_ensemble.py) | Mix factories, optimizer specifications and instances. |
| [23_maximization](23_maximization.py) | Maximize a negative quadratic with a shifted peak. |
| [24_optimizer_comparison](24_optimizer_comparison.py) | Compare under equal objective caps. |
| [25_complete_research_experiment](25_complete_research_experiment.py) | Record paired runs and compute per-problem summaries. |

### Stateful optimizers and migration

| Script | What to inspect |
|---|---|
| [26_particle_swarms](26_particle_swarms.py) | Exchange particles across velocity, phase, comprehensive and quantum PSO. |
| [27_wolves_whales](27_wolves_whales.py) | Cooperate across opposition-based wolves and feedback-driven whales. |
| [28_evolutionary_islands](28_evolutionary_islands.py) | Exchange solutions between a shrinking population and evolution strategies. |
| [29_ecosystems](29_ecosystems.py) | Compare native evaluation costs in a single cooperative run. |
| [30_human_based](30_human_based.py) | Exchange community representatives and solutions from teaching and learning. |
| [31_math_and_harmony](31_math_and_harmony.py) | Migrate into a varying neighborhood alongside a harmony memory. |
| [32_physics_based](32_physics_based.py) | Combine a cooling chain with orbital, opposition and wind searches. |
| [33_swarm_portfolio](33_swarm_portfolio.py) | Inspect accepted exchanges in a heterogeneous swarm portfolio. |
| [34_multiphase](34_multiphase.py) | Inspect the last completed population and best partial observation. |
| [35_swarm_memory](35_swarm_memory.py) | Transfer an evaluated point without copying a foreign velocity or visit table. |
| [36_swarm_schedules](36_swarm_schedules.py) | Compare evaluation costs for different native update schedules. |
| [37_interrupted_transfer](37_interrupted_transfer.py) | Audit a black-box transfer after stopping a tug-of-war search mid-epoch. |
| [38_registered_names](38_registered_names.py) | Use the same qualified class names in Python and benchmark JSON. |
| [39_nested_groups](39_nested_groups.py) | Cooperate across unequal native groups, teachers and a secondary population. |
| [40_special_initialization](40_special_initialization.py) | Measure actual startup costs and exchange between native hierarchies. |
| [41_coevolution](41_coevolution.py) | Exchange vectors between component swarms and two-level block CMA. |
| [42_search_distributions](42_search_distributions.py) | Compare a record shared across full, limited and single-parent strategies. |
| [43_surrogate_islands](43_surrogate_islands.py) | Use native design sizes and a grouped surrogate under one call limit. |
| [44_social_islands](44_social_islands.py) | Mix an election grid, clustered experts and a heap of peers. |
| [45_model_search](45_model_search.py) | Exchange evaluated observations between fitted models and a genetic search. |
| [46_local_search](46_local_search.py) | Exchange points between gradient-based search, pattern search and annealing. |
| [47_adaptive_populations](47_adaptive_populations.py) | Follow population size changes without restarting either DE variant. |
| [48_discrete_islands](48_discrete_islands.py) | Use encoded routes and bit strings on separate homogeneous islands. |

### Advanced transfer and allocation

| Script | What to inspect |
|---|---|
| [49_multitask](49_multitask.py) | Share one call limit across two tasks and transfer a unit chromosome. |
| [50_registry_audit](50_registry_audit.py) | Check the installed release and choose an execution interface before solving. |
| [51_batch_migration](51_batch_migration.py) | Transfer two observed points before the receiver ranks its elite again. |
| [52_stateful_stages](52_stateful_stages.py) | Step each search to a strict per-stage ceiling, including a weight refiner. |
| [53_stage_patience](53_stage_patience.py) | Give unused search calls to the next stage when progress stalls. |
| [54_fair_warmup](54_fair_warmup.py) | Reserve calls for two different population sizes under a tight budget. |
| [55_parallel_levels](55_parallel_levels.py) | Use disjoint quotas in two base searches, then combine their results. |
| [56_parallel_islands](56_parallel_islands.py) | Repeat a synchronous ring with identical island budgets on one and two workers. |
| [57_native_transfers](57_native_transfers.py) | Initialize trees, ions and sampling grids before transferring measured starts. |
| [58_compare_selectors](58_compare_selectors.py) | Compare held-out learned and online selection with separate training costs. |

### Workers, schedules and recovery

| Script | What to inspect |
|---|---|
| [59_process_islands](59_process_islands.py) | Spawn persistent island workers and compare against an equal-quota serial run. |
| [60_async_migration](60_async_migration.py) | Inspect source and destination boundaries during asynchronous migration. |
| [61_worker_budget_audit](61_worker_budget_audit.py) | Independently measure a serial reference and two process-based portfolios. |
| [62_resume_epoch](62_resume_epoch.py) | Complete a PSO epoch across two budget stops on the same optimizer. |
| [63_ensemble_checkpoint](63_ensemble_checkpoint.py) | Pause mid-epoch and continue an island run from a JSON journal. |
| [64_reproducible_async](64_reproducible_async.py) | Compare two concurrent asynchronous runs under deterministic publication. |
| [65_replay_async](65_replay_async.py) | Replay a measured publication order with a fresh objective budget. |
| [66_parallel_checkpoint](66_parallel_checkpoint.py) | Recover an interrupted concurrent island search from a shared JSON journal. |
| [67_resume_initialization](67_resume_initialization.py) | Resume the native multi-population initializer of a tree optimizer. |

### Applied optimization

| Script | What to inspect |
|---|---|
| [68_curve_fitting](68_curve_fitting.py) | Compare independent and cooperative searches on a reproducible decay fit. |

### Custom allocation

| Script | What to inspect |
|---|---|
| [custom_allocation](custom_allocation.py) | Allocate by smoothed observed success. |
