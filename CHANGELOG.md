# Changelog

## 0.1.0 (2027-01-01)

This first release targets Python 3.10+ and MEALPY 3.2.0. See the [release notes](RELEASE.md), [example catalog](examples/README.md) and [compatibility matrix](docs/compatibility.rst).

- Add a worked decay-curve example with separate optimization and held-out evaluation.

- Resume interrupted native initialization with saved starts, per-variable generators and auxiliary populations.
- Checkpoint concurrent ordered island searches and validate all recorded streams before live work resumes.
- Record completion-driven asynchronous publication schedules and replay them on fresh searches.
- Add deterministic asynchronous publication across threads and processes and forward interrupted restart reasons from workers.
- Save and recover single-worker ensemble runs from verified JSON measurement journals, including partial initialization and mid-epoch pauses.
- Resume interrupted standalone native epochs with verified proposal replay and cumulative call limits.
- Retain the attempted seed on skipped process failures and audit worker accounting with a shared external counter.
- Support asynchronous migration with local triggers, bounded per-edge messages and delivery statistics.
- Run cooperative and island searches on persistent spawned workers with central per-call accounting.
- Benchmark all nine strategies in a separate protocol with held-out objectives and audited training costs.
- Add opt-in transfer after native initialization for DevTPO, OriginalCLCO and OriginalPSS.
- Run synchronous cooperative and island searches on concurrent workers with disjoint caps.
- Allow parallel weighted and stacking base searches with per-source minimum budgets and ratios.
- Protect initialization and warm-up reservations from early native epoch overspend.
- Track stage-local incumbents and forward savings after evaluation-based stage patience stops.
- Support stateful execution for independent, weighted, sequential and all four stacking strategies.
- Introduced nine single-objective coordination strategies, custom adapters and MEALPY integration.
- Added call-level accounting, deterministic seed streams, migration, optional supervised selection and plots.
- Added an experiment runner, examples, native equivalence tests and Sphinx guides.
- Added seven PSO variants with explicit migration handling for phase, learning flags, personal memory and contracted bounds.
- Added twelve grey wolf variants and four whale variants, including opposition initialization and stable slot selection in sorted populations.
- Add stateful migration for 20 evolutionary variants, including CMA_ES steps, EP strategies and shrinking OriginalL_SHADE populations.
- Support 29 biological and ecosystem optimizers with colony-specific initialization and rollback tests.
- Add 26 human-based optimizers with DRA community updates, WarSO resets and cultural selection validation.
- Add 17 mathematical and harmony optimizers and distinguish migrants with identical positions from different sources.
- Support 31 physics-based optimizers, including cooling chains, orbital state and weighted opposition searches.
- Enable 58 more swarm optimizers and compare complete proposal sequences and bidirectional island transfers across the registry.
- Restore native history tails after interrupted intermediate updates in seven multi-phase swarms.
- Handle individual memory in 22 additional swarms, including hummingbird visits, opposition starts and DBO position history.
- Support 15 more swarm schedules and allow completed zero-evaluation epochs on tied populations.
- Prevent stale target transfers from interrupted black-box runs using bounded observation storage and explicit provenance.
- Expose a read-only registry of qualified MEALPY class names for Python and benchmark JSON and add a matched-budget variant comparison.
- Add stateful support for 12 classes in nested groups and secondary populations.
- Add stateful support for 11 classes in hierarchies, reefs and special initialization.
- Add stateful support for 9 classes in cooperative subspaces and incremental swarms.
- Add stateful support for 31 classes in distribution adaptation and single-parent strategies.
- Add stateful support for 7 classes in dimension-dependent designs and surrogate populations.
- Add stateful support for 22 classes in elections, heaps, local memories and indexed swarms.
- Add stateful support for 17 classes in population models, active subspaces and genetic records.
- Add stateful support for 18 classes in single-point search, annealing and local derivatives.
- Add stateful support for 11 classes in adaptive populations and split differential evolution.
- Add stateful support for 2 classes in discrete tours and binary partitions.
- Report the missing native evolution step for DS_GWO and guard all execution modes.
- Add a dedicated stateful multitask adapter for both MFEA variants with a shared call limit.
