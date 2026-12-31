Sequential hybridization
========================

Use a broad stage followed by a narrower optimizer. Stage :math:`i+1`
receives :math:`T(P_i,x_i^*,A)` through starting positions.
``order`` accepts repeated indices or names. Supply ``stage_budgets`` in
calls or ``budget_ratios``. The ``early_stopping(name, best, used)``
callback stops the chain when true at a stage boundary.

Choose ``transfer`` from ``best``, ``top_k``, ``population``, ``mixed``
(at most half elites), ``diverse``, ``perturbed`` (Gaussian noise with
standard deviation ``perturbation`` times bound width), ``opposition``
(lower plus upper minus point), ``archive`` or a callback.

Algorithm
---------

.. code-block:: text

   for stage in order
       truncate transferred positions, complete missing rows at random
       solve a fresh stage and charge all initialization calls
       select outgoing points, optionally forward unused quota
       stop if the boundary callback requests it

Interpretation and cost
-----------------------

The incumbent spans all stages even if a transfer loses information.
Repeated identifiers aggregate costs. Maximin selection takes O(top_k P d)
after sorting a population of size P. Random completion adds exploration.
Restarts discard algorithm memory. This is optimizer chaining, with no
supervised boosting or sample reweighting.

See :doc:`research` for the ensemble survey and switching study and :doc:`api` for the full constructor.

Runnable examples
-----------------

.. literalinclude:: ../examples/04_sequential_ensemble.py
   :language: python
