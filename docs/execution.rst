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
   :name: example-52-stateful-stages
   :language: python

Resuming a standalone native epoch
-----------------------------------

A standalone ``MealpyStepAdapter`` takes an in-memory checkpoint when a
call cap could interrupt initialization or evolution. On exhaustion the last complete
population is restored. The ledger keeps the best trial and all costs.
Before calling ``finalize()``, inspect ``can_resume``. Supply the new
**cumulative** limit to ``resume(max_evaluations=...)``. It attempts to
finish initialization or one epoch and returns a completion flag. At an exact
boundary this starts the next epoch. Another interruption retains the
longer prefix. Continue with ``run_steps`` as usual.

MEALPY exposes an entire epoch as one function call. The adapter
re-enters that call on the same native instance with restored RNG state,
population, strategy memory and history tails. It checks proposals in
order and returns the exact measured positions and values for the
completed prefix. No previous objective invocation is repeated or
charged twice. The first previously blocked proposal must also match.
A mismatch raises and disables the adapter. Do not edit its internal
state or change the objective between attempts. Replaying a prefix
costs native computation and O(P d) storage for P measured proposals of
dimension d. The prefix is released on completion or reset.

When the cap interrupts population creation, ``get_best()`` still returns
the best measured point and ``get_population()`` stays empty until
initialization succeeds. The adapter saves the original random streams
and prepared starting positions. Resuming completes the native initializer
on the same optimizer, including auxiliary populations. A successful
initialization leaves ``epoch == 0``. If the new cap exactly matches the
initialization cost, raise it again with ``resume`` to enter epoch one.
If calls remain, use ``step`` or ``run_steps``.

This interface requires an adapter-owned budget. It cannot extend a
coordinator's shared limit, an explicit source ceiling, or a finalized
run. The single-task registry is tested against uninterrupted trajectories
during initialization and at a first evolution boundary. One-trial
epochs may finish exactly at that boundary.

.. literalinclude:: ../examples/67_resume_initialization.py
   :name: example-67-resume-initialization
   :language: python

.. literalinclude:: ../examples/62_resume_epoch.py
   :name: example-62-resume-epoch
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
OriginalPSS require their own native initialization. See the transfer
option below for these classes. BSPGA evaluates distinct starting strings.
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

Transfer after native initialization
------------------------------------

``TPO.DevTPO``, ``CLCO.OriginalCLCO`` and ``PSS.OriginalPSS`` overwrite
ordinary starting rows. By default a requested transfer to one of these
optimizers raises before search. Set ``native_transfer="inject"`` on a
stateful sequential or stacking run, or on any portfolio in restart
mode, to keep the native initialization and then measure transferred rows
again. Other optimizers keep their usual transfer semantics.

The recipient initializes its full internal state first. Up to one
population of transferred rows replaces the worst slots using the
registered migration handler. The remaining slots keep their native
contents. A tree branch can keep a better resident leaf. In restart
mode a new instance and seed are used every time. Incoming migrants are
measured ahead of returning residents. No optimizer state is carried
across restarts. Cooperative and island rounds add the nominal native
initialization cost to the normal restart target for these classes.

Every new observation counts, including initial populations and transferred
rows. Short limits or stage patience can leave no time for transfers or
evolution. Inspect ``metadata["native_transfers"]`` for requested and
installed counts. For online policies allow for initialization, row
evaluations and search when choosing intervals. Direct MEALPY
``starting_solutions`` remain unsupported for these classes.

.. literalinclude:: ../examples/57_native_transfers.py
   :name: example-57-native-transfers
   :language: python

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
   :name: example-37-interrupted-transfer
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
with disjoint limits as described in :doc:`island`. Thread counts are
capped by the number of searches and CPUs. Each MEALPY solve uses single
mode. Set native BLAS thread limits externally when needed. Use a thread-safe
objective, repair and validation function. Thread completion order affects
the history, credits and timings. Fixed quotas support reproducibility
for deterministic independent and synchronous searches without time limits.
For asynchronous exchange, choose ``async_order="deterministic"`` to
publish observations by a repeatable interval schedule and reproduce
histories and credits. The default ``"arrival"`` order depends on worker
latency even at fixed quotas. See :doc:`island` for the timing trade-off.
Equal archive scores use
source name, then arrival within a source. Overlapping, non-transitive
tolerance neighborhoods can still depend on arrival order. For exact
deduplication set ``archive_tolerance=0``. Threads cannot accelerate
every Python objective.

.. literalinclude:: ../examples/17_parallel_execution.py
   :name: example-17-parallel-execution
   :language: python

Persistent processes for cooperative searches
----------------------------------------------

On ``CooperativeEnsemble`` and ``IslandEnsemble``, choose
``parallel_backend="process"`` for Python workloads that can justify
serialization and process startup. The default backend is ``"thread"``.
The coordinator spawns up to ``min(n_jobs, CPU count, island count)``
workers. A request with ``n_jobs=1`` still runs in a child process.
The assignment is round-robin in specification order. Each worker owns
its optimizers for the whole run, taking turns if it hosts several islands.
Stateful execution preserves native memory and random streams across
epochs. Restart execution still creates a fresh optimizer per interval.

The parent owns the archive, policies, global history and hard quotas.
Each worker requests a call before invoking the original objective and
reports success or failure immediately. Startup counts towards
``max_time``. A running call can finish past the deadline. Losing a
worker aborts the solve even with ``error_policy="skip"``, since the
status of an in-flight call may be unknown. An ordinary exception from
the objective can disable just its island with that policy. The failed
call counts toward the quota, and the random seed of that search remains
in ``metadata["seeds"]`` for diagnosis. Inspect
``metadata["worker_pids"]`` and ``metadata["island_limits"]``.
An interprocess round trip per call can dominate inexpensive objectives.

Use a script with a guarded entry point and module-level objectives.
The problem, repair, validation and resolved adapters must be picklable
under Python's spawn method. A lambda objective or an open file in a
problem instance can prevent startup. Optimizer factories are resolved
in the parent. Topology, selection, replacement and acceptance callbacks
stay there. Objective-side mutable objects are process-local. Use explicit
multiprocessing primitives from the spawn context for shared counters.
Respect native BLAS thread limits to avoid oversubscription.

.. literalinclude:: ../examples/59_process_islands.py
   :language: python

Auditing worker budgets
-----------------------

Use a shared count and minimum outside the optimizer to verify call totals
and fitness across process boundaries. The example checks serial and
spawned synchronous execution with the same explicit island limits before
testing asynchronous delivery. For a longer local run set
``MHE_BUDGET=50000 MHE_WORKERS=4`` before the script command. With larger
budgets, increase optimizer epochs as needed. The verification suite
uses coverage.py's multiprocessing and thread support to include both
worker code and coordinator code in the coverage report.

.. literalinclude:: ../examples/61_worker_budget_audit.py
   :name: example-61-worker-budget-audit
   :language: python
