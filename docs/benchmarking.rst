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
