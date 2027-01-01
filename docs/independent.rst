Independent portfolios
======================

Use a multi-start baseline to measure the value of coordination.
Allocate :math:`B_i\approx B w_i/\sum_j w_j` with equal weights or
``allocation="weighted"`` and ``budget_ratios``. Each run sees only its
own generated points. Set ``min_budget`` for a guaranteed quota and
``redistribute=False`` to leave unused calls idle.

Algorithm
---------

.. code-block:: text

   split calls across named optimizers
   for each independent stream, solve within its quota
       in serial mode optionally forward savings to the next search
   return the best completed observation across streams

Interpretation and cost
-----------------------

Each entry of ``optimizer_evaluations`` includes initialization.
Work is the sum of individual run costs plus an incumbent comparison per
observation. Fixed parallel quotas avoid competition for the final calls.
Very small quotas can leave searches uninitialized. Independent searches
cannot learn from each other's discoveries.

See :doc:`research` for online black-box portfolios and :doc:`api` for the full constructor.

Runnable examples
-----------------

.. literalinclude:: ../examples/02_independent_ensemble.py
   :name: example-02-independent-ensemble
   :language: python

.. literalinclude:: ../examples/21_homogeneous_ensemble.py
   :name: example-21-homogeneous-ensemble
   :language: python
