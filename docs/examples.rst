Examples by task
================

Select an example to read its complete Python source in the relevant
chapter. The adjacent ``.py`` link saves just that script. To run one,
use ``python`` followed by its filename. See :doc:`getting_started` for
installation and :doc:`execution` for worker and budget settings.

Use the ``ml`` extra for 12 and 58, ``visualization`` for 18 and
``benchmark`` for 19 and 20. Set ``MHE_BUDGET`` to change the default
evaluation cap in examples 01–25. Scripts that save output use either
a temporary folder or a directory named ``example-output``.

.. contents:: Jump to a topic
   :local:
   :depth: 1

Portfolio strategies
--------------------

* :ref:`01 · Cooperate across a ring on a five-dimensional Sphere <example-01-quickstart>` (:download:`.py <../examples/01_quickstart.py>`)
* :ref:`02 · Allocate calls to explicitly named independent searches <example-02-independent-ensemble>` (:download:`.py <../examples/02_independent_ensemble.py>`)
* :ref:`03 · Evaluate a rank-weighted combination <example-03-weighted-ensemble>` (:download:`.py <../examples/03_weighted_ensemble.py>`)
* :ref:`04 · Chain two searches and revisit the first configuration <example-04-sequential-ensemble>` (:download:`.py <../examples/04_sequential_ensemble.py>`)
* :ref:`05 · Refine elite starts in the original decision space <example-05-stacking-elite>` (:download:`.py <../examples/05_stacking_elite.py>`)
* :ref:`06 · Optimize simplex weights with differential evolution <example-06-stacking-weights>` (:download:`.py <../examples/06_stacking_weights.py>`)
* :ref:`07 · Use separate mixtures on two reproducible random blocks <example-07-stacking-blocks>` (:download:`.py <../examples/07_stacking_blocks.py>`)
* :ref:`08 · Exchange archive elites between restarted searches <example-08-cooperative-ensemble>` (:download:`.py <../examples/08_cooperative_ensemble.py>`)
* :ref:`09 · Execute three islands with differing populations <example-09-island-ensemble>` (:download:`.py <../examples/09_island_ensemble.py>`)
* :ref:`10 · Reallocate using recent gain per call <example-10-adaptive-ensemble>` (:download:`.py <../examples/10_adaptive_ensemble.py>`)
* :ref:`11 · Monitor sliding-window upper confidence bounds <example-11-bandit-ensemble>` (:download:`.py <../examples/11_bandit_ensemble.py>`)
* :ref:`12 · Train a regressor only on separate benchmark trajectories <example-12-learned-ensemble>` (:download:`.py <../examples/12_learned_ensemble.py>`)

Customization and measurement
-----------------------------

* :ref:`13 · Combine a user optimizer with MEALPY <example-13-custom-optimizer>` (:download:`.py <../examples/13_custom_optimizer.py>`)
* :ref:`14 · Clip an extrapolated candidate and evaluate it <example-14-custom-aggregation>` (:download:`.py <../examples/14_custom_aggregation.py>`)
* :ref:`15 · Select migrants and apply a user-defined acceptance rule <example-15-custom-migration>` (:download:`.py <../examples/15_custom_migration.py>`)
* :ref:`16 · Count the calls made during a partial generation <example-16-budget-management>` (:download:`.py <../examples/16_budget_management.py>`)
* :ref:`17 · Independent threads with a deterministic thread-safe objective <example-17-parallel-execution>` (:download:`.py <../examples/17_parallel_execution.py>`)
* :ref:`18 · Save headless diagnostics and release figure resources <example-18-visualization>` (:download:`.py <../examples/18_visualization.py>`)
* :ref:`19 · Use a shifted CEC 2014 instance from OPFUNU <example-19-opfunu-benchmark>` (:download:`.py <../examples/19_opfunu_benchmark.py>`)
* :ref:`20 · Evaluate ENOPPY gear ratio designs with integer decoding <example-20-engineering-optimization>` (:download:`.py <../examples/20_engineering_optimization.py>`)

Experiment design
-----------------

* :ref:`21 · Multi-start optimization from independent random streams <example-21-homogeneous-ensemble>` (:download:`.py <../examples/21_homogeneous_ensemble.py>`)
* :ref:`22 · Mix factories, optimizer specifications and instances <example-22-heterogeneous-ensemble>` (:download:`.py <../examples/22_heterogeneous_ensemble.py>`)
* :ref:`23 · Maximize a negative quadratic with a shifted peak <example-23-maximization>` (:download:`.py <../examples/23_maximization.py>`)
* :ref:`24 · Compare under equal objective caps <example-24-optimizer-comparison>` (:download:`.py <../examples/24_optimizer_comparison.py>`)
* :ref:`25 · Record paired runs and compute per-problem summaries <example-25-complete-research-experiment>` (:download:`.py <../examples/25_complete_research_experiment.py>`)

Stateful optimizers and migration
---------------------------------

* :ref:`26 · Exchange particles across velocity, phase, comprehensive and quantum PSO <example-26-particle-swarms>` (:download:`.py <../examples/26_particle_swarms.py>`)
* :ref:`27 · Cooperate across opposition-based wolves and feedback-driven whales <example-27-wolves-whales>` (:download:`.py <../examples/27_wolves_whales.py>`)
* :ref:`28 · Exchange solutions between a shrinking population and evolution strategies <example-28-evolutionary-islands>` (:download:`.py <../examples/28_evolutionary_islands.py>`)
* :ref:`29 · Compare native evaluation costs in a single cooperative run <example-29-ecosystems>` (:download:`.py <../examples/29_ecosystems.py>`)
* :ref:`30 · Exchange community representatives and solutions from teaching and learning <example-30-human-based>` (:download:`.py <../examples/30_human_based.py>`)
* :ref:`31 · Migrate into a varying neighborhood alongside a harmony memory <example-31-math-and-harmony>` (:download:`.py <../examples/31_math_and_harmony.py>`)
* :ref:`32 · Combine a cooling chain with orbital, opposition and wind searches <example-32-physics-based>` (:download:`.py <../examples/32_physics_based.py>`)
* :ref:`33 · Inspect accepted exchanges in a heterogeneous swarm portfolio <example-33-swarm-portfolio>` (:download:`.py <../examples/33_swarm_portfolio.py>`)
* :ref:`34 · Inspect the last completed population and best partial observation <example-34-multiphase>` (:download:`.py <../examples/34_multiphase.py>`)
* :ref:`35 · Transfer an evaluated point without copying a foreign velocity or visit table <example-35-swarm-memory>` (:download:`.py <../examples/35_swarm_memory.py>`)
* :ref:`36 · Compare evaluation costs for different native update schedules <example-36-swarm-schedules>` (:download:`.py <../examples/36_swarm_schedules.py>`)
* :ref:`37 · Audit a black-box transfer after stopping a tug-of-war search mid-epoch <example-37-interrupted-transfer>` (:download:`.py <../examples/37_interrupted_transfer.py>`)
* :ref:`38 · Use the same qualified class names in Python and benchmark JSON <example-38-registered-names>` (:download:`.py <../examples/38_registered_names.py>`)
* :ref:`39 · Cooperate across unequal native groups, teachers and a secondary population <example-39-nested-groups>` (:download:`.py <../examples/39_nested_groups.py>`)
* :ref:`40 · Measure actual startup costs and exchange between native hierarchies <example-40-special-initialization>` (:download:`.py <../examples/40_special_initialization.py>`)
* :ref:`41 · Exchange vectors between component swarms and two-level block CMA <example-41-coevolution>` (:download:`.py <../examples/41_coevolution.py>`)
* :ref:`42 · Compare a record shared across full, limited and single-parent strategies <example-42-search-distributions>` (:download:`.py <../examples/42_search_distributions.py>`)
* :ref:`43 · Use native design sizes and a grouped surrogate under one call limit <example-43-surrogate-islands>` (:download:`.py <../examples/43_surrogate_islands.py>`)
* :ref:`44 · Mix an election grid, clustered experts and a heap of peers <example-44-social-islands>` (:download:`.py <../examples/44_social_islands.py>`)
* :ref:`45 · Exchange evaluated observations between fitted models and a genetic search <example-45-model-search>` (:download:`.py <../examples/45_model_search.py>`)
* :ref:`46 · Exchange points between gradient-based search, pattern search and annealing <example-46-local-search>` (:download:`.py <../examples/46_local_search.py>`)
* :ref:`47 · Follow population size changes without restarting either DE variant <example-47-adaptive-populations>` (:download:`.py <../examples/47_adaptive_populations.py>`)
* :ref:`48 · Use encoded routes and bit strings on separate homogeneous islands <example-48-discrete-islands>` (:download:`.py <../examples/48_discrete_islands.py>`)

Advanced transfer and allocation
--------------------------------

* :ref:`49 · Share one call limit across two tasks and transfer a unit chromosome <example-49-multitask>` (:download:`.py <../examples/49_multitask.py>`)
* :ref:`50 · Check the installed release and choose an execution interface before solving <example-50-registry-audit>` (:download:`.py <../examples/50_registry_audit.py>`)
* :ref:`51 · Transfer two observed points before the receiver ranks its elite again <example-51-batch-migration>` (:download:`.py <../examples/51_batch_migration.py>`)
* :ref:`52 · Step each search to a strict per-stage ceiling, including a weight refiner <example-52-stateful-stages>` (:download:`.py <../examples/52_stateful_stages.py>`)
* :ref:`53 · Give unused search calls to the next stage when progress stalls <example-53-stage-patience>` (:download:`.py <../examples/53_stage_patience.py>`)
* :ref:`54 · Reserve calls for two different population sizes under a tight budget <example-54-fair-warmup>` (:download:`.py <../examples/54_fair_warmup.py>`)
* :ref:`55 · Use disjoint quotas in two base searches, then combine their results <example-55-parallel-levels>` (:download:`.py <../examples/55_parallel_levels.py>`)
* :ref:`56 · Repeat a synchronous ring with identical island budgets on one and two workers <example-56-parallel-islands>` (:download:`.py <../examples/56_parallel_islands.py>`)
* :ref:`57 · Initialize trees, ions and sampling grids before transferring measured starts <example-57-native-transfers>` (:download:`.py <../examples/57_native_transfers.py>`)
* :ref:`58 · Compare held-out learned and online selection with separate training costs <example-58-compare-selectors>` (:download:`.py <../examples/58_compare_selectors.py>`)

Workers, schedules and recovery
-------------------------------

* :ref:`59 · Spawn persistent island workers and compare against an equal-quota serial run <example-59-process-islands>` (:download:`.py <../examples/59_process_islands.py>`)
* :ref:`60 · Inspect source and destination boundaries during asynchronous migration <example-60-async-migration>` (:download:`.py <../examples/60_async_migration.py>`)
* :ref:`61 · Independently measure a serial reference and two process-based portfolios <example-61-worker-budget-audit>` (:download:`.py <../examples/61_worker_budget_audit.py>`)
* :ref:`62 · Complete a PSO epoch across two budget stops on the same optimizer <example-62-resume-epoch>` (:download:`.py <../examples/62_resume_epoch.py>`)
* :ref:`63 · Pause mid-epoch and continue an island run from a JSON journal <example-63-ensemble-checkpoint>` (:download:`.py <../examples/63_ensemble_checkpoint.py>`)
* :ref:`64 · Compare two concurrent asynchronous runs under deterministic publication <example-64-reproducible-async>` (:download:`.py <../examples/64_reproducible_async.py>`)
* :ref:`65 · Replay a measured publication order with a fresh objective budget <example-65-replay-async>` (:download:`.py <../examples/65_replay_async.py>`)
* :ref:`66 · Recover an interrupted concurrent island search from a shared JSON journal <example-66-parallel-checkpoint>` (:download:`.py <../examples/66_parallel_checkpoint.py>`)
* :ref:`67 · Resume the native multi-population initializer of a tree optimizer <example-67-resume-initialization>` (:download:`.py <../examples/67_resume_initialization.py>`)

Applied optimization
--------------------

* :ref:`68 · Compare independent and cooperative searches on a reproducible decay fit <example-68-curve-fitting>` (:download:`.py <../examples/68_curve_fitting.py>`)

Custom allocation
-----------------

* :ref:`Allocate by smoothed observed success <example-custom-allocation>` (:download:`.py <../examples/custom_allocation.py>`)
