Fitting a decay curve with two optimizers
=========================================

Suppose a sensor measures a signal that decays to a constant background.
Estimate three parameters from the readings, then ask whether exchanging
solution vectors changed the result under the same evaluation budget.
This tutorial uses only the core installation.

Run the experiment
------------------

:download:`Download the complete script <../examples/68_curve_fitting.py>`
or run it from a checkout.

.. code-block:: sh

   python examples/68_curve_fitting.py

The script writes ``independent-42.json`` and ``cooperative-42.json`` under
``example-output/decay/``. Set ``MHE_OUTPUT`` to keep experiments separate.
A new run with the same seed and output directory replaces these two files.
To change the call cap on a POSIX shell, run

.. code-block:: sh

   MHE_OUTPUT=example-output/long MHE_BUDGET=1200 python examples/68_curve_fitting.py

Model and data
--------------

At time :math:`t` the predicted value is

.. math::

   \hat{y}(t) = A \exp(-k t) + b.

The encoded vector is ordered as amplitude :math:`A`, rate :math:`k` and
background :math:`b`. The bounds allow different physical scales. A strictly
positive lower bound on the rate keeps the signal decaying.

The example generates 80 synthetic readings with one fixed noise vector.
Every fourth reading goes into a test set, leaving 60 observations for
optimization. This measures interpolation within the observed time range.
Use a chronological holdout if the intended application is forecasting.
For real measurements, replace ``observations()`` with a reader returning
two equal-length, finite, one-dimensional arrays. Choose bounds using
domain knowledge before examining the test errors.

The loss is the mean squared residual over the training observations.
It is deterministic for each parameter vector. Randomizing the noise
inside the loss would change the experiment each time an optimizer
evaluates a candidate. The seed used for synthetic data is independent
of the optimizer seed.

What changes between searches
------------------------------

Both methods use the same named PSO and DE configurations, stateful
execution, equal population sizes, and the same root seed. A fresh
optimizer is constructed for every run. The independent baseline keeps
the two trajectories separate. The cooperative run exchanges up to two
candidates every two completed epochs on a two-way ring. The default
replacement rule admits an incoming candidate only if it improves the
selected resident. Fitness can be reused for these deterministic transfers.

Each method has its own cap. At the default 480 calls per method the
whole experiment uses 960 optimization calls. With an odd cap the swarm
receives the extra call. Larger caps may go partly unused when native
epochs finish. A list maintained by the loss independently audits the
number of invocations and the best measured value.

.. literalinclude:: ../examples/68_curve_fitting.py
   :name: example-68-curve-fitting
   :language: python
   :linenos:

Reading the output
------------------

* ``train_rmse`` is the square root of the best observed training loss.
  Both reported errors use the original measurement units.
* ``test_rmse`` uses the 20 readings withheld from every optimizer.
  This separate prediction step does not invoke the training objective.
* ``nfe`` counts training objective invocations, including initialization
  and trials in a final incomplete epoch.
* ``migrations`` counts attempted candidate transfers. Read
  ``history.migrations`` in the JSON file and filter on ``accepted``
  to count accepted transfers. The independent baseline has none.
* ``solution`` in each JSON record contains the fitted parameters.
  Use ``metadata`` to recover software versions, seeds and optimizer settings.

For a new dataset first check the residuals against time. A persistent
trend can indicate a missing model term. If the fit hits a bound, check
units and justify any change in the search range. To compare strategies,
repeat with paired seeds, report actual calls and keep hyperparameter
selection separate from final evaluation. A single pair of runs does
not establish which strategy is preferable.

See :doc:`visualization` for diagnostics, :doc:`benchmarking` for repeated
experiments and :doc:`checkpoints` for resuming expensive runs.
