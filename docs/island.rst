Synchronous islands
===================

Use separated populations to control diffusion. The adjacency matrix
:math:`M_{ij}=1` permits transfer from i to j. ``topology`` accepts
``ring``, ``bidirectional_ring``, ``fully_connected``, ``star``,
``grid``, ``random``, ``small_world`` or a square binary matrix with zero
diagonal. The last graph generator adds shortcuts to a ring.
``edge_probability`` controls random edges or shortcut attempts.
``directed=False`` symmetrizes edges. A ring is directed by default.
``island_budgets`` supplies individual hard ceilings in optimizer order.

Algorithm
---------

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
Synchronous rounds run serially.

See :doc:`research` for PyGMO's island architecture and :doc:`api` for the full constructor.

Runnable examples
-----------------

.. literalinclude:: ../examples/09_island_ensemble.py
   :language: python
