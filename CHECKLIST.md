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
and step semantics separate. No publication or remote changes.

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

## Local verification for 0.1.0

Both environments used the published MEALPY 3.2.0 distribution on macOS
arm64. All 330 hashed Python files in the development installation matched
the wheel's RECORD. The [compatibility guide](docs/compatibility.rst) lists
the numerical dependencies and exact registered optimizer classes.

| Check | Observed outcome |
|---|---|
| CPython 3.12.13 with extras | 4,646 passed, 0 failed, 0 skipped |
| CPython 3.10.20 with runtime dependencies and pytest | 4,637 passed, 0 failed, 9 optional tests skipped |
| Statement coverage | 2,528 of 2,635 statements, 95.94% overall |
| Coverage by component | Core 95.01%, ensemble 94.62%, budget 97.33%, adapters 98.47% |
| Examples | 51 numbered scripts, custom allocation and README quick start succeeded |
| Local checks | Ruff lint and format, Sphinx with warnings as errors, wheel, sdist and strict Twine checks passed |
| Installation | Clean wheel environment passed pip check, both quick starts and examples 39 through 51 outside the checkout |

The full suite recorded 615 warnings and the minimum-dependency run
recorded 242. MEALPY reports a version change in OriginalSHADE, deprecates
L_SHADE, uses the deprecated NumPy fix function in TSA and can divide by
zero in LARO's rank calculation. The Python 3.10 environment also reported
matrix multiplication warnings in evolution strategies, distribution
models, LaMCTS, L2SMEA and surrogate utilities.
The observed objective values remained finite. The minimum-dependency
run skipped tests for scikit-learn, OPFUNU and ENOPPY.
The local builds used preinstalled build dependencies with
`python -m build --no-isolation`. All 30 package Python files in the
wheel and 143 package, test, example, documentation and benchmark files
in the source archive matched their source bytes.

### Measured experiments

- The requested 30-dimensional Sphere configuration with seed 42 used
  50,000 externally counted calls. Source totals were PSO 12,510, DE
  12,510, GWO 12,500 and WOA 12,480. The reported fitness
  7.253789049314073e-39 matched the best observed value and the returned
  solution. There were 356 accepted transfers in 492 recorded attempts.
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
  `benchmark-results/smoke-registry-expanded/` and
  `benchmark-results/registry-expanded/`. Two seeds support integration checks
  only and do not establish performance advantages.
- The repeated migration regression suite exercised the 138 new real-valued classes
  in 414 migration runs, with dimension and seed pairs (6, 12), (9, 1)
  and (5, 17). Repeated transfers preserved measured position-fitness pairs
  and actual call counts. The multitask example consumed 140 calls per
  model across two objectives, including one chromosome transfer.
- The learned example collected four training trajectories for 1,920 calls
  and evaluated two held-out shifts for 480 calls each.

### Boundaries and follow-up

The GitHub workflows were prepared locally. Remote CI and the large research
configuration have not been run. Before publication, check the other Python
and platform targets. Revisit DS_GWO if a published MEALPY release adds
a native update. Test more long runs and problem dimensions, especially
for variable-cost initialization, shrinking populations and binary trees.
Require fresh equivalence and state-injection tests before relaxing the
pinned MEALPY dependency.
Use independent benchmark families and adequate repetitions for inference.
