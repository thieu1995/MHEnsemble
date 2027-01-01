Execution and measurement
=========================

Evaluation accounting
---------------------

``EvaluationBudget.claim`` reserves a call under a lock immediately before
invocation. The objective runs outside the lock. Every invocation counts,
including failed calls, initialization, optional lazy objective-dimension
probes, restarted populations, aggregation and refinement. Probes performed
by the caller on a preconstructed Problem before solve are outside the run.
There is no general objective cache.

The ledger retains completed points even on an interrupted epoch.
``max_time`` is checked before a new call. An in-flight objective can
finish later. If no valid point was observed there is no honest incumbent
and the run raises an exception. Default ``error_policy="raise"`` propagates
errors. ``skip`` disables a failing scheduled optimizer and records its error.
Validation and coordination errors still propagate.

The archive keeps the best observation in each absolute coordinate
neighborhood defined by ``archive_tolerance``. Select with ``best``,
``diverse`` (maximin from the best) or ``random``. An evaluated candidate
has a run-local context token. A new run requires a new evaluation.
Use ``reevaluate=True`` in stateful cooperation to measure transferred
points again. The acceptance test uses the sender's observation. A fresh
observation at the receiver may be worse. In restart mode a fresh MEALPY
search evaluates the new starts. BSPGA can skip duplicate strings. Short
restarted intervals can spend all calls on initialization, so allow enough
for subsequent evolution.
With stochastic objectives the best single sample may be
optimistic. Report replicated evaluations and uncertainty separately.

Stepping independent searches and stages
-----------------------------------------

All nine ensembles support ``execution_mode="stateful"`` with registered
MEALPY classes. Independent, weighted, sequential and stacking ensembles
default to ``black_box``. Stateful stages initialize once and advance that
instance to its own quota. Each subsequent sequential stage receives new
starts and a new random stream, even when it repeats an optimizer. A
stacking refiner steps in decision or weight space as configured. All
reported evaluations remain in the original problem's coordinates.

Inspect ``metadata["stateful_runs"]`` for completed epochs and interruption
flags per stage. A partial epoch contributes all measured points to the
incumbent ledger. Only the last complete population is available for
population transfer. If initialization itself was cut short, the best
measured observation is available. See :doc:`compatibility` for classes
requiring native initialization.

.. literalinclude:: ../examples/52_stateful_stages.py
   :language: python

Initialization reservations
---------------------------

Before the first step, stateful cooperation, islands and online
schedulers reserve nominal initialization calls for each remaining arm.
Some optimizers run extra trials during initialization. When such trials
hit a reservation, the ledger keeps the observations and reports
``metadata["partial_initialization"]``. Only fully initialized arms
may continue. See :doc:`adaptive` for warm-up targets.

Population transfer and migration
---------------------------------

The black-box adapter truncates a supplied transfer pool in order and
fills missing rows with new encoded samples. DevTPO, OriginalCLCO and
OriginalPSS require their own native initialization. Use stateful migration
for those classes. BSPGA evaluates distinct starting strings.
Stateful migration keeps the same optimizer instance, including its RNG.
Select ``best`` for one point, ``top_k`` for up to the migration size,
``random``, ``tournament`` (up to three contestants), ``diverse`` or
``fitness_distance`` (maximin distance weighted by inverse rank).
Replacement supports ``worst``, ``random``, ``most_similar``,
``only_if_better`` or ``diversity``. The last replaces an inferior neighbor
or replaces the worst if nearest-neighbor separation increases.
An optional ``acceptance(migrant, resident)`` can veto a proposed slot.
Restart acceptance refers to the next starting population. Transfer of
identical deterministic fitness earns no new incumbent improvement.

Interrupted black-box transfers
-------------------------------

Some native solvers write a new position before its objective call.
If a budget stops that call, the old target can still be attached to
the new position. For ``TWO.OriginalTWO``, ``TWO.EnhancedTWO``,
``FFA.MLFA_GD``, ``ICA.OriginalICA``, ``SSpiderO.OriginalSSpiderO``,
``PO.OriginalPO``, both ChameleonSA variants, ``DSO.OriginalDSO`` and classes
outside the verified registry, an interrupted
black-box solve exports the best completed observation from that solve,
then the most recent other observations up to its population size.
These are measured trials and can include rejected proposals. A completed
solve exports its native final population. This rule also applies when
using explicit restart mode.

Inspect ``MealpyAdapter.population_source`` for ``"observations"`` or
``"native"``. The result records affected solves by optimizer name and
cumulative per-optimizer call count in ``metadata["interrupted_transfers"]``.
This field is omitted when no such interruption occurred. The additional
buffer holds at most one population plus the incumbent. No objective is
replayed to repair a stale target. Stateful runs use the last completed
population and retain partial observations separately.

.. literalinclude:: ../examples/37_interrupted_transfer.py
   :language: python

Reproducibility and parallel execution
---------------------------------------

Set an integer ``seed``. NumPy SeedSequence provides separate streams for
optimizers, topology, migration, transfer and policies. ``metadata`` stores
entropy, backend seeds, versions, workers, modes and optimizer settings.
Keep objective randomness independent and explicitly seeded. Record the
software environment with your data. Repetition assumes deterministic
callbacks and identical numerical libraries.

Independent, weighted and stacking portfolios run their base searches
with ``n_jobs > 1``. Cooperative and island runs also support threads
with disjoint limits and synchronous exchange as described in :doc:`island`.
All five use outer threads,
capped by the number of searches and CPUs. Each MEALPY solve uses single
mode. Set native BLAS thread limits externally when needed. Use a thread-safe
objective, repair and validation function. Thread completion order affects
the history, credits and timings. Fixed quotas keep final results reproducible
for deterministic searches without time limits. Equal archive scores use
source name, then arrival within a source. Overlapping, non-transitive
tolerance neighborhoods can still depend on arrival order. For exact
deduplication set ``archive_tolerance=0``. Threads cannot accelerate
every Python objective. Process pools are unsupported. Lambda factories are
also unsuitable for standard multiprocessing pickling.

.. literalinclude:: ../examples/17_parallel_execution.py
   :language: python
