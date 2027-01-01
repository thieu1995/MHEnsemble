Cooperative search
==================

Use periodic exchange when discoveries in one search may guide another.
For each permitted edge :math:`i\rightarrow j`, select up to
``migration_size`` observations. Exchange every ``migration_interval``
stateful epochs, after ``stagnation`` rounds without global improvement
or when any population falls below ``diversity_threshold``.
``sharing`` selects ``population``, ``archive`` grouped by origin, or
``global_best`` along outgoing edges of its source.

In ``restart`` mode one round allocates up to
:math:`P_i(1+\mathrm{migration\_interval})` calls for each fresh solve.
With ``native_transfer="inject"``, the three special initializers described
in :doc:`execution` receive their nominal setup cost in addition.
Exchange is at restart boundaries. Short intervals can spend most calls
on reinitialization. With ``n_jobs > 1`` workers complete a full round
before the coordinator selects migrants. Selection, acceptance and
the replacement policy run on the coordinator. Injection and any
re-evaluation run where the receiving optimizer lives. Use thread-safe
objectives with threads or picklable problems with
``parallel_backend="process"``. See :doc:`island` for fixed quotas and
:doc:`execution` for worker ownership.

Algorithm
---------

.. code-block:: text

   initialize all live populations or start a fresh restart round
   advance each eligible search once
   when triggered, freeze all outgoing selections
   apply acceptance and replacement rules once per destination slot
   repeat until the cap or all searches finish

Interpretation and cost
-----------------------

Accepted events record the origin, sender, destination and cycle.
A worst-slot scan costs O(P) per migrant. Nearest-neighbor substitution
costs O(Pd). Frequent sharing can reduce diversity. PSO migrants get
new velocities and personal bests. ABC resets replaced trial counters.
Global parameter memories in JADE and SHADE survive.

See :doc:`research` for AMALGAM and SPO and :doc:`api` for the full constructor.

Runnable examples
-----------------

.. literalinclude:: ../examples/08_cooperative_ensemble.py
   :language: python
