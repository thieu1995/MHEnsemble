Extension points
================

Optimizer adapters
------------------

Subclass ``OptimizerAdapter``, call its constructor with the population
size and implement ``search(problem, seed, starting_solutions)``. Evaluate
only via the supplied ``problem.obj_func``. Propagate budget stops,
honor the seed and store evaluated position-fitness pairs for transfer.
Use unrun adapter prototypes that support deep copying. Declare
``supports_starts=False`` when necessary. Opt in to ``parallel_safe`` only
for independent thread-safe instances. There is no generic stateful adapter
fallback for unregistered optimizers.

.. literalinclude:: ../examples/13_custom_optimizer.py
   :name: example-13-custom-optimizer
   :language: python

Custom aggregation
------------------

An aggregation callback receives a fitness-sorted matrix and aligned weights.
Return one vector. For mixed spaces supply a problem ``repair(x)`` as well.
Optional ``validate(x)`` returns a boolean after repair. Keep repair
idempotent because transferred starts may pass through repair again.

.. literalinclude:: ../examples/14_custom_aggregation.py
   :name: example-14-custom-aggregation
   :language: python

Custom allocation policies
--------------------------

Pass a callable as ``allocation`` on AdaptiveEnsemble. It receives a list of
arm dictionaries and prior shares for active arms. Each row contains
``source``, ``weight``, ``quality``, ``stagnation``, ``improvement``,
``relative``, ``per_evaluation``, ``success_rate`` and ``mean_improvement``.
Return one finite nonnegative weight per row with a positive sum. The
framework applies exploration mixing and integer bounds. The following
policy discounts arms with recent failures.

.. literalinclude:: ../examples/custom_allocation.py
   :name: example-custom-allocation
   :language: python

Custom migration
----------------

A selector receives fitness-ordered candidates, a count and a generator.
Return at most that many existing candidates. A replacement callable
receives the current population, migrant, eligible indices and generator.
Return one eligible index or None. Custom sequential transfers receive
ordered elites, destination size and a generator.

.. literalinclude:: ../examples/15_custom_migration.py
   :name: example-15-custom-migration
   :language: python
