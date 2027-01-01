Island migration
================

Use separated populations to control diffusion. The adjacency matrix
:math:`M_{ij}=1` permits transfer from i to j. ``topology`` accepts
``ring``, ``bidirectional_ring``, ``fully_connected``, ``star``,
``grid``, ``random``, ``small_world`` or a square binary matrix with zero
diagonal. The last graph generator adds shortcuts to a ring.
``edge_probability`` controls random edges or shortcut attempts.
``directed=False`` symmetrizes edges. A ring is directed by default.
``island_budgets`` supplies individual hard ceilings in optimizer order.

Synchronous algorithm
---------------------

.. code-block:: text

   create a seeded graph and independent streams
   advance live islands to the next synchronization boundary
   collect all outgoing migrants before any replacement
   process destinations and incoming edges in index order
   continue only on eligible islands

Interpretation and cost
-----------------------

Inspect ``metadata["topology"]`` and ``migration_history`` together.
The matrix costs O(K²) storage. Exchange scales with the number of edges,
migration size and replacement cost. Frozen sends prevent multi-hop travel
in one round. Incoming edge order can matter when target slots fill.
Set ``n_jobs > 1`` to advance independent islands concurrently within each
synchronous round. The default ``migration_mode="synchronous"`` also
accepts the abbreviation ``"sync"``. Before a round starts each island already has a hard
call limit. If ``island_budgets`` is omitted, parallel stateful runs
fund nominal initializations first and divide surplus calls equally.
A budget too small for initialization is split as in :doc:`adaptive`.
Parallel restart runs split calls equally. An early finish leaves that
island's unused quota unspent. For comparable serial and parallel
experiments, set the same explicit limits in both runs. Inspect
``metadata["island_limits"]`` to verify the effective caps.

See :doc:`research` for PyGMO's island architecture and :doc:`api` for the full constructor.

Runnable examples
-----------------

.. literalinclude:: ../examples/09_island_ensemble.py
   :name: example-09-island-ensemble
   :language: python

.. literalinclude:: ../examples/56_parallel_islands.py
   :name: example-56-parallel-islands
   :language: python

.. literalinclude:: ../examples/59_process_islands.py
   :name: example-59-process-islands
   :language: python

Asynchronous migration
----------------------

Set ``migration_mode="asynchronous"`` (or ``"async"``) to let a
fast worker start another interval while a slower island is still
searching. This works for both ``IslandEnsemble`` and
``CooperativeEnsemble`` with either ``parallel_backend``. Explicit
``island_budgets`` or the same disjoint automatic quotas used by
parallel synchronous runs bound all calls. A worker serves its assigned
islands in rotation. With one worker the scheduler interleaves islands
in a repeatable order and there is no computational overlap.

.. code-block:: text

   start one eligible island per available worker
   when an island finishes its own interval
       publish an immutable snapshot if the local trigger fires
       replace the previous pending snapshot on each outgoing edge
       return the island to its worker's queue if still active
       pick the next island assigned to that worker
       apply its waiting snapshots while its population is idle
       advance that island without waiting for the other workers

A stateful sender counts complete epochs after initialization. An
interrupted epoch contributes measured points but sends no snapshot.
Restart mode counts fresh search intervals and exchanges at each
completed slice. A stateful receiver can accept at boundary zero, after
native initialization. A restarting receiver first needs an evaluated
population. Accepted rows are transferred to its next fresh solve.
Each receiving batch uses source specification order, assigns each
recipient slot at most once and defers native sorting to the end.

Stagnation measures unchanged source best fitness across its own search
intervals. Diversity uses the source's current population. These triggers
take priority over the periodic trigger. For ``sharing="global_best"``,
the incumbent owner sends the current ledger incumbent at publication.
Archive sharing freezes that source's entries under the ledger lock.
Workers never mutate another island's optimizer. Re-evaluation is charged
to the recipient and can exhaust its quota before the next interval.

Messages and reproducibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each directed edge holds at most one packet of up to ``migration_size``
candidates. The queue therefore needs at most O(E k d) coordinates for E
edges, k migrants and dimension d. A newer packet supersedes a waiting one.
Pending packets expire when the recipient finishes. In
``metadata["asynchronous"]``, ``sent`` equals ``delivered`` plus
``superseded`` plus ``expired``. Delivery counts packets passed to a
replacement batch. Candidate acceptance is recorded separately in
``migration_history``. Inspect ``peak_pending`` and per-source ``cycles``
even when ``save_history=False``.

For asynchronous events ``cycle`` and ``source_cycle`` give the sender's
local count, and ``destination_cycle`` gives the recipient's count
before the next interval. In the default ``async_order="arrival"`` mode,
``sent_nfe`` and ``nfe`` are the global calls
claimed by send and delivery time, respectively. Calls already in flight
can finish later. A seed determines native random streams. Concurrent
completion order changes which snapshots survive, when RNG draws are
used and potentially the final solution. Report worker count, backend,
mode, quotas and repeated runs.

.. literalinclude:: ../examples/60_async_migration.py
   :name: example-60-async-migration
   :language: python

To run the same example using spawned workers in a POSIX shell, use
``MHE_BACKEND=process python examples/60_async_migration.py``.

Deterministic asynchronous publication
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``async_order="deterministic"`` on either ensemble with an explicit
seed and ``max_time=None``. This policy lets optimizers execute concurrently
and publish one interval at a time without a round barrier. For example,
a small population can initialize and publish two completed epochs while
a larger population is still waiting to publish its initialization.

Each worker has a logical clock in objective calls. On dispatch, estimate
the next interval by the nominal initialization cost, the previous epoch
cost (initially population size), or the restart slice, clipped to the
remaining quota. Select the earliest projected finish and break ties by
worker index. Wait only for that interval, advance the clock by actual
usage (at least one tick), then publish and reschedule the worker. Fresh
measurements at delivery also advance its clock. Workers retain the same
round-robin ownership as in arrival mode.

The coordinator reserves calls immediately and buffers completed trials
privately for each in-flight interval. At publication it applies the
observations in local order to the archive, credits, histories and shared
incumbent. A partial epoch contributes all measured points. Failed
invocations consume a slot. Migration happens only between intervals.
The ``nfe`` and ``sent_nfe`` axes now count published calls. They may lag the
physical invocation count until the last interval is published. With
history enabled, ``metadata["asynchronous"]["schedule"]`` lists optimizer
names in publication order, including initialization and partial slices.

Use identical effective worker counts, quotas, configurations, software
versions, deterministic objectives and repeatable callbacks. Keep
decisions independent of elapsed time, process IDs, concurrency and
external mutable state. Timing, physical invocation order and worker IDs
still vary. Waiting for a designated interval can cost throughput.
Additional memory is proportional to the trial vectors in one outstanding
interval per worker, even with history off.

.. literalinclude:: ../examples/64_reproducible_async.py
   :name: example-64-reproducible-async
   :language: python

Recording and replaying a live schedule
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Choose ``async_order="record"`` with history enabled to study schedules
driven by actual worker latency. The coordinator takes the next finished
interval, publishes all of its measurements in local order and applies the
same migration rules as in deterministic publication. A fast worker can
send several times while another worker is still computing. The resulting
order can differ on each fresh recording. The default ``"arrival"`` mode
exposes individual observations immediately. Recording at interval
boundaries is a distinct protocol. An old arrival-mode migration log is
insufficient to reconstruct it.

Save the result as JSON. Pass
``result.metadata["asynchronous"]["schedule"]`` as ``async_schedule`` with
``async_order="replay"``. A schedule from deterministic publication also
works. Replay waits for each named in-flight interval in turn. Unknown
names and malformed schedules fail validation. If an expected interval
is unavailable or the schedule is too short or long, the run raises an
error. Such mismatches may only become apparent after consuming calls.
Use the same seed, effective worker count, island order, quotas, problem,
policies and optimizer settings. The schedule contains names alone and
cannot detect all configuration changes. Verify trajectories against the
original result. Recording and replay both require an explicit seed and
no wall-clock limit.

Each replay is a fresh experiment and charges all evaluations again.
For continuation of a paused experiment with an ordered schedule see
:doc:`checkpoints`. Replay reproduces publication and migration decisions.
Physical call order, elapsed time and process IDs can change.

.. literalinclude:: ../examples/65_replay_async.py
   :name: example-65-replay-async
   :language: python
