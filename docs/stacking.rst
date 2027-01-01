Second-level optimization
=========================

Use ``base_optimizers`` to propose candidates, then let ``final_optimizer``
refine them. ``base_budget_ratio`` determines the first-level fraction.
An explicit ``reserve`` in calls takes precedence. Base savings flow to the
second level. ``stacking_strategy`` chooses one of four spaces.

* ``elite_population`` merges the best observation and final-population
  elites per search up to ``top_k``. ``deduplicate`` applies a tolerance.
* ``archive`` uses the shared archive across all completed observations.
  Both decision-space methods use greedy maximin selection and random fill.
* ``weights`` projects each latent vector onto the simplex using
  :math:`w_i=\max(0,v_i-\tau)`, choosing :math:`\tau` so the sum is one.
  The objective sees the repaired vector :math:`X^\top w`.
* ``blocks`` partitions coordinates using an integer count or explicit
  lists covering each index once. ``random_blocks`` permutes coordinates
  before equal splitting. Each group has independent weights.
  ``block_mode="selection"`` copies the block with largest weight.
  ``weighted`` blends it.

Algorithm
---------

.. code-block:: text

   fit base searches under their combined quota
   build elite starts or a unit hypercube of latent coefficients
   solve the second level with the remaining calls
   evaluate mapped points in the original space, retaining all incumbents

Interpretation and cost
-----------------------

The ``@final`` record is in the original search space. G independent
groups cost O(G K log K + Kd) per mixture. Pairwise duplicate removal
is quadratic in the candidate pool. A full-vector mixture stays inside
the convex hull before repair. Blocks expand that space but may break
dependencies. The analogy with supervised stacking is a second decision
level. There is no out-of-fold prediction step.

See :doc:`research` for the stacking API and ensemble survey and :doc:`api` for the full constructor.

Runnable examples
-----------------

.. literalinclude:: ../examples/05_stacking_elite.py
   :name: example-05-stacking-elite
   :language: python

.. literalinclude:: ../examples/06_stacking_weights.py
   :name: example-06-stacking-weights
   :language: python

.. literalinclude:: ../examples/07_stacking_blocks.py
   :name: example-07-stacking-blocks
   :language: python

.. literalinclude:: ../examples/16_budget_management.py
   :name: example-16-budget-management
   :language: python

Parallel base searches
----------------------

``min_budget`` and ``budget_ratios`` apply inside the first-level
budget. Set ``n_jobs`` to use fixed concurrent quotas with a thread-safe
objective. In serial execution ``redistribute=True`` passes savings to
later base searches. All remaining calls are then available to the
single final optimizer. Latent coefficients always follow the order
of successful base searches in the supplied configuration.

.. literalinclude:: ../examples/55_parallel_levels.py
   :name: example-55-parallel-levels
   :language: python
