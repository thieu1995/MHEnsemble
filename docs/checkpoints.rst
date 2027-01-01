Pausing and recovering ensemble searches
=========================================

Choose the final budget up front. The controller uses it to plan stage
allocations, warm-up and island quotas. To stop midway, call
``solve(problem, checkpoint_path=path, objective_id="sphere-v1", pause_after=75)``.
The result reports ``termination_reason="checkpoint"`` if a 76th call would
have been requested. If the search ends naturally first, the file is
marked finished. A fresh solve refuses to overwrite an existing file.

Recreate the same ensemble and problem, even in another interpreter.
Call ``resume(problem, path, objective_id="sphere-v1")`` to finish. Pass a
larger cumulative ``pause_after`` to pause again below the original cap.
Use an exclusive path per run and only one writer. A finished file cannot
be resumed. Keep an independent copy of any pause you intend to revisit.

.. literalinclude:: ../examples/63_ensemble_checkpoint.py
   :name: example-63-ensemble-checkpoint
   :language: python

What is restored
----------------

The JSON journal stores the root entropy (including for ``seed=None``),
configuration, versions, numerical bounds, each source, repaired position,
migration provenance and scalar fitness, plus the first pending proposal.
It contains no executable code or pickled optimizer. A fresh controller
repeats the deterministic search calculations. It checks each proposal
in order, supplies the historical observation exactly once, and verifies
the first unmeasured proposal before returning to live evaluation. This
rebuilds populations, native state, archive, inboxes and allocation
decisions, even during initialization or a partial epoch. Repeated points
after the boundary are evaluated normally.

All nine ensembles support this for deterministic single-worker execution
with the thread backend, ``error_policy="raise"`` and no time limit. Use
the same Python, NumPy, MHEnsemble and MEALPY versions, numerical
environment, problem and optimizer configuration. The caller must
version the objective, data, fitted selector, custom adapters, callbacks
and repair functions in ``objective_id``. The library cannot detect changes
to their meaning. Callbacks and optimizer factories run again during replay.
Avoid external side effects, time-dependent selectors, stochastic
objectives and unseeded external state. A checksum detects accidental
corruption. Use trusted files and treat them as sensitive experiment data.

Costs and recovery points
-------------------------

``nfe``, per-source costs, contributions and histories include restored
measurements. ``metadata["checkpoint"]`` reports ``restored_evaluations``,
``new_evaluations`` and ``status``. Runtime and event times describe the
current invocation including replay. Account separately for wall time in
earlier sessions. Storage and memory grow as O(N d) for N evaluations of
dimension d, including when history is disabled. Each write serializes
the entire journal. Replay costs the earlier search computations without
repeating the recorded objective invocations.

For recovery after an unexpected failure, add ``checkpoint_interval=100``
on each invocation. Before the next evaluation after each multiple of
100 the controller flushes a temporary file and atomically replaces the
last snapshot. An explicit pause always writes its own snapshot.
Only calls in a successfully written snapshot are protected. Uncommitted
calls after it, including failures or interrupted external work, can be
repeated after a crash. Track that extra cost externally or use explicit
pauses when every call must be accounted for across sessions.

For a single initialized optimizer with an exhausted call budget, see
:doc:`execution` for in-memory epoch continuation with a larger limit.

Concurrent cooperative and island searches
------------------------------------------

For ``CooperativeEnsemble`` and ``IslandEnsemble``, choose
``migration_mode="asynchronous"`` and ``async_order="deterministic"`` or
``"replay"`` with the original complete schedule. Both thread and process
workers support checkpointing in stateful and restart execution. Keep the
same effective number of workers, optimizer specifications, backend,
full budget and seed. The same restrictions on callbacks, time limits and
failures apply. Concurrent synchronous, arrival and recording modes have
no stable order for all shared decisions and reject checkpoints. See
:doc:`island` for publication rules.

The parent reserves new calls under a lock, counting all restored and
outstanding measurements toward the pause threshold. In process mode
each worker sends its proposal to the parent before calling the objective.
At an explicit pause, new calls stop and already granted calls finish.
The parent writes one journal with ordered observations per island and
any blocked proposals. A pause can occur in a native epoch or during a
migrant re-evaluation. Physical latency can change how many measurements
come from each island at that instant. The partial result includes every
completed observation, including measurements from unfinished intervals.
Its provisional order can differ from the final publication history.
Pending packets appear in ``metadata["asynchronous"]["pending"]``.

Resume first performs a read-only reconstruction to verify **all**
recorded streams before allowing a new measurement on any island. The
live pass then reconstructs the same prefixes and continues. Budget and
reported NFE include a restored call exactly once. Plan for two passes
over the earlier native search work, and two sets of worker launches for
a process resume. Periodic checkpoints are written on a new request after
crossing an interval and include completed observations only. For strict
accounting over planned sessions use ``pause_after``.

.. literalinclude:: ../examples/66_parallel_checkpoint.py
   :name: example-66-parallel-checkpoint
   :language: python

Run with spawned processes using
``MHE_BACKEND=process python examples/66_parallel_checkpoint.py`` in a POSIX shell.
