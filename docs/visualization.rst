Visualization and attribution
=============================

Every plotting function returns a figure and axes. Pass ``ax`` to reuse an
existing axes, ``figsize`` for a new figure, ``colors`` for a palette and
``path`` ending in PNG, PDF or SVG to save it. ``log=True`` requests a
logarithmic axis with symmetric log for ranges including nonpositive values.
Use ``MPLBACKEND=Agg`` in headless environments. Global curves count
completed observations. Individual curves use each arm's own observations.

Credit definitions
------------------

* ``improvements`` counts strict portfolio incumbent updates after the first
  valid evaluation. ``improvement`` sums their direction-adjusted gains.
* ``improvement_per_evaluation`` divides by that source's actual calls.
* ``allocation_percent`` uses the actual total as denominator.
* ``accepted_migrants`` counts accepted transfers by origin.
* ``migration_improvements`` separates incumbent changes on migrant
  re-evaluation from the receiving optimizer's local search improvements.
* ``useful_aggregates`` counts strict updates from ``@aggregation``.

These are descriptive statistics. Ordering effects and information already
shared with other optimizers prevent causal interpretation. Population
diversity uses mean absolute deviation from the coordinate-wise median,
reported at coordination boundaries. Use ``save_history=False`` when
only final records matter. Plots that need absent data raise ValueError.

.. literalinclude:: ../examples/18_visualization.py
   :name: example-18-visualization
   :language: python
