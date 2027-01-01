Adaptive resource allocation
============================

Use repeated allocations to react to changing search rates. Choose
``allocation`` from ``uniform``, ``static`` with ``weights``,
``improvement``, ``relative``, ``per_evaluation``, ``success_rate``,
``rank``, ``softmax``, ``probability_matching`` and ``adaptive_pursuit``.
Rank and softmax use incumbent utility. Other performance rules average
over ``window`` with optional exponential factor ``ema``.
Probability matching normalizes measured gain per call.
Pursuit moves shares toward leading arms by ``learning_rate``.
Mix probabilities with uniform mass :math:`\epsilon/K` using ``exploration``.
If all arms stall for ``stagnation`` intervals the schedule resets to uniform.

Algorithm
---------

.. code-block:: text

   initialize and top up each arm toward warmup_budget
   compute shares from completed intervals
   split allocation_interval calls within min_allocation and max_allocation
   subtract prior whole-epoch overspend and execute positive targets
   drop exhausted arms and reallocate at the next decision

Interpretation and cost
-----------------------

Each selection records its actual cost and measured progress. The bounded
integer plan sums to the available interval before overspend adjustments.
A short last interval relaxes lower bounds. The sliding summaries cost
O(K window) per decision plus ranking. Progress-based credit can favor
short-lived improvements. If initialization cannot fit, each stateful arm
gets one call where feasible and a proportional share of remaining slots.
Partial initializations terminate after their quota.

See :doc:`research` for EDEV and Thierens and :doc:`api` for the full constructor.

Runnable examples
-----------------

.. literalinclude:: ../examples/10_adaptive_ensemble.py
   :name: example-10-adaptive-ensemble
   :language: python

Tight warm-up budgets
---------------------

Adaptive and learned runs reserve calls for the other optimizers even
when a whole epoch of the first optimizer would exceed its share.
The first pass funds nominal initialization. The second tops up each
arm to its target. Shortfalls after initialization are split in
proportion to the remaining requests. The targets are available in
``metadata["warmup_targets"]``. An arm interrupted mid-epoch retains
its measured improvements and leaves the active set. With surplus
budget a complete epoch may still exceed the target.

.. literalinclude:: ../examples/54_fair_warmup.py
   :name: example-54-fair-warmup
   :language: python
