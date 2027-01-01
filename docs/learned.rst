Learned selection
=================

An offline regressor predicts next-interval gain per call
:math:`\widehat{\Delta_i/n_i}=h(z_i)`. After ``warmup_budget``
use ``selection="offline"`` to hold the best predicted arm until it
finishes, or ``dynamic`` to rescore after each ``selection_interval``.
Supply an ``estimator`` with ``fit`` and ``predict``.

Feature order is last gain, average change in population mean,
fitness standard deviation, median deviation, diameter, stagnant pulls,
success rate, calls remaining, pairwise rank, nearest other elite
distance, mean and standard deviation of historical gain per call,
then a one-hot arm identifier. Use the same ordered portfolio at
training and deployment. ``window`` controls historical summaries.

Algorithm
---------

.. code-block:: text

   on training instances, warm up and select the least-funded arm
   record its features before the pull
   measure its actual gain per call afterward and label that row
   fit once on training rows only
   on unseen problems select the highest predicted gain

Interpretation and cost
-----------------------

See :doc:`benchmarking` for a matched-budget comparison with eight other
strategies on held-out objective families. Training returns separate objective cost. Regressor fitting consumes CPU
time outside the deployment budget. The example withholds two shifted
instances from training. For generalization across families hold out
entire families and tune hyperparameters on separate validation data.
The label is an observed outcome under the collection policy. It cannot
identify the counterfactual gain of a different choice. Exact diameter
costs O(P²d) per arm plus model inference.

See :doc:`research` for the trajectory switching study and :doc:`api` for the full constructor.

Runnable examples
-----------------

.. literalinclude:: ../examples/12_learned_ensemble.py
   :name: example-12-learned-ensemble
   :language: python
