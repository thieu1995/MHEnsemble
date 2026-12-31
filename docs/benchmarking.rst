Benchmarking
============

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
   :language: python
