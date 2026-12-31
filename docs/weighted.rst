Weighted solution aggregation
=============================

Use consensus when nearby high-quality points plausibly share a basin.
The default evaluates :math:`x=\sum_i w_i x_i` with nonnegative unit-sum
weights. ``weighting`` accepts ``uniform``, ``user`` (supply ``weights``),
``rank`` (inverse competition rank), ``fitness`` (shifted utility),
``softmax`` (utility differences divided by ``temperature``),
``improvement`` (first to best gain), ``diversity`` (distance from the
centroid) and ``hybrid`` (equal mixture of diversity and rank shares).
Equal utilities yield equal weights.

``aggregation`` chooses ``mean``, coordinate ``median``,
``weighted_median`` (first value reaching half the mass),
``elite_centroid`` using ``top_k``, ``best`` or a callable.
Supplied weights follow optimizer order before fitness sorting.

Algorithm
---------

.. code-block:: text

   reserve a call for a new point if the budget permits
   search independently and order observed incumbents by cost
   compute weights, combine, repair and evaluate the point
   keep the best observation including the original incumbents

Interpretation and cost
-----------------------

Inspect ``history.aggregations`` for evaluated fitness and weights.
A mean costs O(Kd) after ranking. Weighted medians sort each coordinate.
Rank calculation uses O(K²) comparisons. A mean of the optima −1 and +1
of (x² − 1)² is worse than both, so elitism matters. The ``best`` rule
selects an existing point without a new call.

See :doc:`research` for the ensemble survey and :doc:`api` for the full constructor.

Runnable examples
-----------------

.. literalinclude:: ../examples/03_weighted_ensemble.py
   :language: python
