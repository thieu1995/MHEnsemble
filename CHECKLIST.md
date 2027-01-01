# Implementation and verification

- [x] 1. Inspect MIT repository, published research, package interfaces and PyPI wheel.
- [x] 2. Implement the objective ledger, history, archive, results and adapter boundary.
- [x] 3. Implement and exercise independent, weighted, sequential and stacking strategies.
- [x] 4. Match native lifecycle and verify injection for explicitly registered classes.
- [x] 5. Verify synchronous migration and restarted populations.
- [x] 6. Exercise adaptive allocation, bandit policies and trajectory learning.
- [x] 7. Implement analysis, plots and export.
- [x] 8. Write documentation and runnable examples.
- [x] 9. Run the scientific tests, examples and smoke benchmark.
- [x] 10. Verify local builds, metadata, clean installation, lint, tests and documentation.

The reference is the unmodified PyPI wheel for MEALPY 3.2.0 on CPython 3.12.
Count actual calls at the objective boundary. Preserve the best completed
evaluation independently of epoch completion. Compare single-mode stepping
with native single-mode execution before using it for migration. Keep restart
and step semantics separate. See [release notes](RELEASE.md) for the distribution contents.

## Registry expansion on `dev/0.1.0`

- [x] Verify exact classes against the installed MEALPY 3.2.0 wheel. Of
  401 distinct classes exposed by its registry, 398 work in single-objective
  stateful portfolios. Two more use a dedicated multitask controller.
  The remaining class, DS_GWO, inherits an empty evolution method.
- [x] Commit each family with compatibility notes, tests and a runnable
  example. See [examples 26 through 51](docs/portfolios.rst).
- [x] Compare every proposed position and fitness in order, native histories,
  final populations, counts, random streams and relevant internal state.
  Exercise both directions, heterogeneous island exchange for real-valued
  cases, homogeneous discrete islands, starts, restarts and independent
  outer threads where supported.
- [x] Check partial generations against an external objective log for all
  registered classes. Protect [black-box transfers](docs/execution.rst)
  from stale targets on in-place updates. See example 37.
- [x] Check all qualified names in Python and the benchmark runner. Verify
  [the variant protocol](benchmarks/registry.json) and example 38.
- [x] Audit the 143 classes remaining after the first expansion. Add 140
  single-objective classes in ten groups, starting with nested populations
  and special initialization (examples 39 through 48).
- [x] Compare both MFEA variants against native multiple-task runs and
  charge cross-task transfers to the receiving task (example 49).
- [x] Verify registry completeness, guard the missing DS_GWO evolution
  step and expose an execution-interface diagnostic (example 50).
- [x] Exercise repeated migration with several recipient slots and shared
  measurement contexts (example 51). Run the regression suite with
  `python -m pytest -q tests/test_repeated_migration.py`.

## Ensemble execution and resource limits

| Strategy | Default mode | Other mode | Concurrent work with n_jobs |
|---|---|---|---|
| Independent | black_box | stateful | Individual searches |
| Weighted | black_box | stateful | Base searches |
| Sequential | black_box | stateful | Serial stages |
| Stacking | black_box | stateful | Base searches across all four strategies |
| Cooperative | stateful | restart | Synchronous rounds or asynchronous messages |
| Island | stateful | restart | Synchronous rounds or asynchronous messages |
| Adaptive | stateful | restart | Serial decisions |
| Bandit | stateful | restart | Serial decisions |
| Learned | stateful | restart | Serial decisions |

- [x] Compare native solves and [stepped stages](examples/52_stateful_stages.py)
  for complete generations. Check smaller quotas against an external counter.
- [x] Verify [stage patience](examples/53_stage_patience.py) and the
  transfer of the latest local incumbent in a repeated chain.
- [x] Reserve [warm-up calls](examples/54_fair_warmup.py) before expensive
  initializations and early whole epochs.
- [x] Check [parallel refinement](examples/55_parallel_levels.py) and
  [synchronous exchange](examples/56_parallel_islands.py) against serial
  runs with the same disjoint quotas. The final optimizer and migration
  callbacks remain on the coordinator.
- [x] Exercise [post-initialization injection](examples/57_native_transfers.py)
  for DevTPO, OriginalCLCO and OriginalPSS, including partial transfers.
  Native starting rows are still unavailable in these three classes.
- [x] Add a [held-out selection example](examples/58_compare_selectors.py)
  and an [all-strategy protocol](benchmarks/strategies.json). Validate
  training and deployment separation, costs, predicted decisions and replay.
- [x] Exercise [spawned island workers](examples/59_process_islands.py)
  with independent objective logs, worker loss, callback failures,
  heterogeneous islands, partial initialization and live migration.
- [x] Verify [asynchronous migration](examples/60_async_migration.py)
  in threads and processes. Block one island until three independent
  sends demonstrate continued progress. Check quotas, delivery ordering,
  inbox limits, triggers, interrupted searches and expired packets.
- [x] Compare [external counters](examples/61_worker_budget_audit.py)
  with all three execution schedules. Preserve the seed and failed
  invocation count when a process error disables an optimizer.
- [x] Check [partial epoch continuation](examples/62_resume_epoch.py)
  against uninterrupted execution, including repeat stops, repair,
  restored random streams and migration before interruption.
- [x] Compare [file recovery](examples/63_ensemble_checkpoint.py) with
  uninterrupted runs across all nine ensembles and both modes, including
  initialization, repeat pauses and reopening in a new interpreter.
- [x] Verify [deterministic asynchronous publication](examples/64_reproducible_async.py)
  with reversed worker latency, stateful and restart searches, both
  parallel backends, reevaluation, partial intervals and local triggers.
- [x] [Record and replay](examples/65_replay_async.py) interval order
  under forced concurrency, including expired or superseded packets,
  unequal assignments, shared archives and invalid schedules.
- [x] Recover [concurrent checkpoints](examples/66_parallel_checkpoint.py)
  in threads and spawned processes with exact call counts, repeated stops,
  replayed schedules, periodic snapshots and full validation before new work.
- [x] [Resume population initialization](examples/67_resume_initialization.py)
  across the single-task registry, including auxiliary populations, binary
  trees, permutations and repaired user starts.

- [x] Add a [worked curve fit](docs/curve_fitting.rst) and complete
  [example index](examples/README.md) with checks for held-out errors,
  source allocations and recorded evaluation counts.
- [x] Validate the tag-specific distribution workflow with actionlint
  and check local artifacts with Twine and an independent installation.

## Local verification for 0.1.0

Both environments used the published MEALPY 3.2.0 distribution on macOS
arm64. All 330 hashed Python files in the development installation matched
the wheel's RECORD. The [compatibility guide](docs/compatibility.rst) lists
the numerical dependencies and exact registered optimizer classes.

| Check | Observed outcome |
|---|---|
| CPython 3.12.13 with extras | 5,828 passed, 0 failed, 0 skipped |
| CPython 3.10.20 with runtime dependencies and pytest | 5,817 passed, 0 failed, 11 optional tests skipped |
| Statement coverage | 3,566 of 3,696 statements, 96.48% overall |
| Coverage by component | Core 95.73%, ensemble 95.97%, budget 97.53%, adapters 98.55% |
| Coverage with child processes | Process backend 94.42%, asynchronous scheduler 99.45%, checkpoints 93.05% |
| Examples | 68 numbered scripts, custom allocation and README quick start succeeded |
| Local checks | Ruff lint and format, Sphinx with warnings as errors, wheel, sdist and strict Twine checks passed |
| Installation | Clean wheel with the all extra passed pip check and ran all 70 scripts outside the checkout |

The full suite recorded 795 warnings and the minimum-dependency run
recorded 261. MEALPY reports a version change in OriginalSHADE, deprecates
L_SHADE, uses the deprecated NumPy fix function in TSA and can divide by
zero in LARO's rank calculation. The Python 3.10 environment also reported
matrix multiplication warnings in evolution strategies, distribution
models, LaMCTS, L2SMEA and surrogate utilities.
The observed objective values remained finite. The minimum-dependency
run skipped tests for scikit-learn, OPFUNU and ENOPPY.
The local builds used preinstalled build dependencies with
`python -m build --no-isolation`. All 33 package Python files in the
wheel and 183 package, test, example, documentation and benchmark files
in the source archive matched their source bytes.

### Reproducing the release checks

For an ordinary installation from the working tree run `python -m pip install .`.
To reproduce the development checks in a fresh Python 3.12 virtual environment
from the repository root, run the following commands.

```sh
python -m pip install -e '.[dev]'
python -m pip check
ruff check .
ruff format --check .
python -m pytest -q --tb=short --cov=mhensemble --cov-report=term-missing --cov-report=json --cov-fail-under=90
for script in examples/*.py; do python "$script" || exit 1; done
MHE_BACKEND=process python examples/60_async_migration.py
python examples/62_resume_epoch.py
python examples/63_ensemble_checkpoint.py
MHE_BACKEND=process python examples/64_reproducible_async.py
MHE_BACKEND=process python examples/65_replay_async.py
MHE_BACKEND=process python examples/66_parallel_checkpoint.py
python examples/67_resume_initialization.py
MHE_BUDGET=50000 MHE_WORKERS=4 python examples/61_worker_budget_audit.py
python -m benchmarks.run --config benchmarks/smoke.json
python -m benchmarks.run --config benchmarks/registry.json
python -m benchmarks.run --config benchmarks/strategies.json
python -m sphinx -W -E -b html docs docs/_build/html
python -m build --no-isolation
python -m twine check --strict dist/*
```

For a separate minimal environment, install with
`python -m pip install . pytest` and run `python -m pytest -q --tb=short`.
Install the built wheel using
`python -m pip install dist/mhensemble-0.1.0-py3-none-any.whl` in a fresh
environment to check package discovery outside the working tree.

### Measured experiments

- In a separate clean-wheel audit, four islands used DevTPO, JADE,
  OriginalHHO and OriginalABC on three spawned workers. They maximized
  a six-dimensional negative shifted Sphere with seed 52, archive
  sharing and deterministic asynchronous publication. In both stateful
  and restart mode, a shared external counter measured 317 calls before
  a pause and 583 new calls after recovery. Each resumed run reproduced
  its uninterrupted convergence curve, publication schedule, contribution
  totals and migration events. The stateful run recorded 42 candidate
  events and the restart run recorded 45.
- The requested 30-dimensional Sphere configuration with seed 42 used
  50,000 externally counted calls. Source totals were PSO 12,510, DE
  12,510, GWO 12,500 and WOA 12,480. The reported fitness
  7.253789049314073e-39 matched the best observed value and the returned
  solution. There were 356 accepted transfers in 492 recorded attempts.
- A separate audit used the same function and seed with a fixed 12,500
  calls per island. Serial and four-process synchronous solutions and
  all 492 migration events matched exactly. The best observed score in
  both runs was 6.655058250689267e-39. The four-process asynchronous
  run recorded 159 delivered packets and 477 candidate events. The
  shared external counter and the optimization ledger both measured
  50,000 evaluations in each schedule. Asynchronous traffic and scores
  can vary across repetitions. This test establishes accounting and
  synchronous equivalence for this configuration.
- The smoke protocol ran 16 methods on Sphere and Ackley in five dimensions
  with seeds 42 and 73. All 64 runs used exactly 240 evaluations each,
  totaling 15,360. Minimum observed fitness across these trials was
  0.0002515131929176533 on Sphere and 0.0439387110017333 on Ackley.
  The expanded registry run used `benchmark-results/smoke-registry/` to
  preserve the original output. Five of the 64 final fitness values changed
  from the initial implementation, all in cooperative or island methods
  after the migration changes.
- The variant protocol ran six methods on the same two functions and seeds.
  All 24 runs used 240 calls each, totaling 5,760. Local output is under
  `benchmark-results/registry/`. Repeating both protocols on the current
  code reproduced the solutions, fitness, convergence, per-source counts
  and contributions in all 88 runs. The latest local outputs are in
  `benchmark-results/smoke-checkpoints-final/` and
  `benchmark-results/registry-checkpoints-final/`. Two seeds support integration
  checks only and do not establish performance advantages.
- The all-strategy protocol used Sphere and Ackley at dimension 5 with seeds
  42 and 73. All 36 deployments spent 240 calls each, totaling 8,640.
  Six separate training trajectories on Griewank, Rastrigin and Rosenbrock
  used 1,440 calls and yielded 42 labeled samples. The fitted selector
  made 28 decisions. Repeating the protocol reproduced all solutions,
  scores, convergence curves, source counts, credits and predictions.
  Local output is in `benchmark-results/strategies-checkpoints/` and
  `benchmark-results/strategies-checkpoints-final/`.
- An additional budget sweep covered 864 runs with PSO and DE across
  all nine strategies, both supported modes, minimization and maximization,
  and 24 caps between 1 and 101. It tested shifted four-dimensional
  quadratics, with the sign reversed for maximization. An external counter
  verified all 29,484 calls and each best observed position and score.
  The learned selector used 204 separate training calls on a quartic.
  These checks were separate from the pytest totals.
- The repeated migration regression suite exercised the 138 new real-valued classes
  in 414 migration runs, with dimension and seed pairs (6, 12), (9, 1)
  and (5, 17). Repeated transfers preserved measured position-fitness pairs
  and actual call counts. The multitask example consumed 140 calls per
  model across two objectives, including one chromosome transfer.
- The learned example collected four training trajectories for 1,920 calls
  and evaluated two held-out shifts for 480 calls each.

### Boundaries and follow-up

Remote CI and release status are available in
[GitHub Actions](https://github.com/thieu1995/MHEnsemble/actions).
The large research configuration has not been run. Synchronous threading requires thread-safe
objectives and explicit limits for direct comparison to serial islands.
A hard island quota retires the interrupted arm and keeps its measurements.
Standalone stepping can extend the call cap during initialization or an
epoch. For ensemble recovery choose the full budget before solving and
use [explicit pauses](docs/checkpoints.rst). A crash can lose measurements
since the last periodic snapshot. Concurrent checkpoints require deterministic
or replayed asynchronous publication. A parallel resume verifies every
stream before the live pass, which adds computation and worker startup time.
Process workers require picklable problems. The default asynchronous arrival
order can change the outcome when the operating system schedules workers
differently. Use a fixed seed and deterministic publication or replay a
recorded interval schedule for repeatable results with pure objectives.
Verify new Python and platform targets before adding compatibility claims.
Revisit DS_GWO if a published MEALPY release adds a native update.
Test more long runs and problem dimensions, especially
for variable-cost initialization, shrinking populations and binary trees.
Require fresh equivalence and state-injection tests before relaxing the
pinned MEALPY dependency.
Use independent benchmark families and adequate repetitions for inference.
