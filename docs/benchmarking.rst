Benchmarking
============

Compare searches on a common budget
-----------------------------------

Begin with a single optimizer, an independent pair and a cooperative
pair. Each method receives the same cap. Check ``nfe`` to see how many
calls each method used before you compare their final values.

.. literalinclude:: ../examples/24_optimizer_comparison.py
   :name: example-24-optimizer-comparison
   :language: python

Benchmark and engineering problems
----------------------------------

Install ``mhensemble[benchmark]`` for the next two examples. OPFUNU
provides the shifted function and its bounds. Respect each function's
supported dimensions and its reference optimum when interpreting scores.

.. literalinclude:: ../examples/19_opfunu_benchmark.py
   :name: example-19-opfunu-benchmark
   :language: python

For the ENOPPY gear ratio design, the search runs in a continuous box.
The objective rounds the proposed vector to integer tooth counts before
scoring it. Use the same rounding rule when reporting the final design.

.. literalinclude:: ../examples/20_engineering_optimization.py
   :name: example-20-engineering-optimization
   :language: python

Repeat the experiment
---------------------

Run the small protocol from a checkout with the ``benchmark`` extra.

.. code-block:: sh

   python -m benchmarks.run --config benchmarks/smoke.json

The runner compares seven single optimizers with nine ensemble baselines
on matched evaluation caps. Each independent run has its own seed. Use
the repository's ``benchmarks/README.md`` for configuration and output
schemas. Check actual calls before ranking. Report the dimension, bounds,
stopping policy, seeds, implementation versions and raw trajectories.
Summarize repeated seeds within each problem before comparing algorithms.

Registered optimizer variants
-----------------------------

Use any qualified name from :doc:`compatibility` as a standalone method,
portfolio member or stacking refiner. Configure its parameters under the
same key in ``optimizers``. The following protocol compares three registered
classes, independent search, synchronous islands and stacking with a
separate refinement class. It runs two problems with two seeds.

.. code-block:: sh

   python -m benchmarks.run --config benchmarks/registry.json

.. literalinclude:: ../benchmarks/registry.json
   :language: json

Check native population constraints first. For example, the CEM
configuration selects four of twelve agents. The registry verifies
execution with specified inputs. It cannot guarantee a feasible or
fully spent budget for every parameter combination. The runner rejects
short runs to preserve matched costs.

Statistical assumptions
-----------------------

The optional Friedman statistic compares at least three methods on matched
independent blocks. Paired two-sided Wilcoxon tests against a prespecified
reference assume independent, symmetrically distributed paired differences.
Use one summary per independent problem, keep the same block order for all
methods and avoid treating related dimensions, seeds or epochs as independent
problem draws. Holm correction covers the family of comparisons to the
reference. Positive rank-biserial effect favors the reference for
minimization. Small smoke experiments are for integration checks only.

.. literalinclude:: ../examples/25_complete_research_experiment.py
   :name: example-25-complete-research-experiment
   :language: python

All nine strategies with a held-out selector
---------------------------------------------

Install the ``ml`` and ``benchmark`` extras. Run the separate protocol
to include supervised selection without changing the default smoke cost.

.. code-block:: sh

   python -m benchmarks.run --config benchmarks/strategies.json

Before the deployment workers start, the runner collects round-robin
trajectories on the training functions. The response for each feature
row is the next interval's measured improvement per evaluation for that
optimizer. One random forest fits all training rows with a fixed seed
and a single worker. The ordered portfolio and feature definitions stay
fixed. Only predictions are made on the held-out functions. The runner
rejects shared function names, including the supported OPFUNU aliases
for Sphere and Ackley. Check mathematical relationships between any
other functions when designing a study.

The ``training`` and ``training_summary`` files report the observation
cost, numbers of rows, collection times and fitting time separately
from ``raw`` deployment costs. For the total experiment budget add
``training_nfe`` once to the sum of deployment calls. The learned
method records eligible arms and predictions for every model decision.
Use those records to audit the deployed policy.

.. literalinclude:: ../benchmarks/strategies.json
   :language: json

.. literalinclude:: ../examples/58_compare_selectors.py
   :name: example-58-compare-selectors
   :language: python
