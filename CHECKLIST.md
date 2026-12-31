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

## Local verification for 0.1.0

Both environments used the published MEALPY 3.2.0 distribution on macOS
arm64. All 330 hashed Python files in the development installation matched
the wheel's RECORD. The [compatibility guide](docs/compatibility.rst) lists
the numerical dependencies and exact registered optimizer classes.

| Check | Observed outcome |
|---|---|
| CPython 3.12.13 with extras | 455 passed, 0 failed, 0 skipped |
| CPython 3.10.20 with runtime dependencies and pytest | 446 passed, 0 failed, 9 optional tests skipped |
| Statement coverage | 1,816 of 1,916 statements, 94.78% overall |
| Coverage by component | Core 94.94%, ensemble 94.54%, budget 97.33% |
| Examples | 25 numbered scripts, custom allocation and README quick start succeeded |
| Local checks | Ruff lint and format, Sphinx with warnings as errors, wheel, sdist and strict Twine checks passed |
| Installation | Clean wheel environment passed pip check and both quick starts outside the checkout |

The test suite emitted ten upstream warnings about the changed OriginalSHADE
implementation. The minimum-dependency run skipped tests for scikit-learn,
OPFUNU and ENOPPY. The local builds used preinstalled build dependencies
with `python -m build --no-isolation`. The wheel and source distribution
were compared byte for byte with every Python source file in mhensemble.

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
  Local output is under `benchmark-results/smoke/`. These are integration
  observations only. Two seeds do not support general performance claims.
- The learned example collected four training trajectories for 1,920 calls
  and evaluated two held-out shifts for 480 calls each.

### Boundaries and follow-up

The GitHub workflows were prepared locally. Remote CI and the large research
configuration have not been run. Before publication, check the other Python
and platform targets. Require fresh equivalence and state-injection tests
before expanding the registry or relaxing the pinned MEALPY dependency.
Use independent benchmark families and adequate repetitions for inference.
