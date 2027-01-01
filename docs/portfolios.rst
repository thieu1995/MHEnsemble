Verified MEALPY portfolios
==========================

Each example runs with the core dependencies. Use the exact class names
from :doc:`compatibility`. A shared evaluation ceiling includes all
initializations and partial epochs.

Particle swarms
---------------

This ring exchanges positions between swarms with different velocity and
personal memory rules. The recipient creates its own particle and inherits
the measured target. An explicit re-evaluation costs another call.

.. literalinclude:: ../examples/26_particle_swarms.py
   :language: python

Grey wolf and whale variants
----------------------------

This example mixes opposition-based initialization, a chaotic map,
feedback and mutualism. Inspect the call counts to see the cost variation
across members even when they finish the same number of rounds.

.. literalinclude:: ../examples/27_wolves_whales.py
   :language: python

Evolutionary variants
---------------------

Compare per-island spending as one population shrinks and two retain their size.

.. literalinclude:: ../examples/28_evolutionary_islands.py
   :language: python

Biological and ecosystem optimizers
-----------------------------------

Inspect call counts for four populations of the same nominal size.

.. literalinclude:: ../examples/29_ecosystems.py
   :language: python

Human-based optimizers
----------------------

Run a maximization problem on a star with four different search mechanisms.

.. literalinclude:: ../examples/30_human_based.py
   :language: python

Mathematical optimizers and harmony search
------------------------------------------

Exchange points with a hill climber whose live neighborhood is smaller than its initial population.

.. literalinclude:: ../examples/31_math_and_harmony.py
   :language: python

Physics-based search
--------------------

Use a ring to exchange candidates between a single chain and three populations.

.. literalinclude:: ../examples/32_physics_based.py
   :language: python

Swarms with native population updates
-------------------------------------

Count accepted transfers by original source on a shifted objective with heterogeneous bounds.

.. literalinclude:: ../examples/33_swarm_portfolio.py
   :language: python

Multi-phase swarms
------------------

Interrupt the second phase and compare the exposed population with the best actual observation.

.. literalinclude:: ../examples/34_multiphase.py
   :language: python

Swarms with individual memory
-----------------------------

Use a shared evaluator to transfer a measured solution between four different optimizer families.

.. literalinclude:: ../examples/35_swarm_memory.py
   :language: python

Swarm schedules and variable trial counts
-----------------------------------------

Print per-step call counts on a landscape with plateaus.

.. literalinclude:: ../examples/36_swarm_schedules.py
   :language: python

Nested groups and secondary populations
---------------------------------------

Migrate between uneven clusters, teaching teams and a sailfish search.

.. literalinclude:: ../examples/39_nested_groups.py
   :language: python

Hierarchies, reefs and special initialization
---------------------------------------------

Check initialization costs and start support before combining native hierarchies.

.. literalinclude:: ../examples/40_special_initialization.py
   :language: python

Cooperative subspaces and incremental swarms
--------------------------------------------

Exchange full solutions across differently partitioned search spaces.

.. literalinclude:: ../examples/41_coevolution.py
   :language: python

Distribution adaptation and single-parent strategies
----------------------------------------------------

Share records between natural, limited-memory and single-parent strategies.

.. literalinclude:: ../examples/42_search_distributions.py
   :language: python

Dimension-dependent designs and surrogate populations
-----------------------------------------------------

Inspect automatic design sizes and count native measurements across three islands.

.. literalinclude:: ../examples/43_surrogate_islands.py
   :language: python

Elections, heaps, local memories and indexed swarms
---------------------------------------------------

Use different native population sizes for elections, clusters, heaps and swarms.

.. literalinclude:: ../examples/44_social_islands.py
   :language: python

Population models, active subspaces and genetic records
-------------------------------------------------------

Run four different fitted search models on a maximization objective.

.. literalinclude:: ../examples/45_model_search.py
   :language: python

Single-point search, annealing and local derivatives
----------------------------------------------------

Compare actual call counts for single-point arms with different per-step costs.

.. literalinclude:: ../examples/46_local_search.py
   :language: python

Adaptive populations and split differential evolution
-----------------------------------------------------

Inspect the live population after each native generation.

.. literalinclude:: ../examples/47_adaptive_populations.py
   :language: python

Discrete tours and binary partitions
------------------------------------

Run two route optimizers and two binary partition optimizers on separate problems.

.. literalinclude:: ../examples/48_discrete_islands.py
   :language: python

Multifactorial search on separate tasks
---------------------------------------

Transfer a chromosome between two objectives with different dimensions.
Each destination evaluates incoming chromosomes on its own objective.

.. literalinclude:: ../examples/49_multitask.py
   :language: python

Check the execution interface
-----------------------------

Inspect a grouped search, a multitask optimizer and a class without a native evolution step.

.. literalinclude:: ../examples/50_registry_audit.py
   :language: python

Repeated migration from two sources
-----------------------------------

The three optimizers share an objective ledger and independent random
streams. Each round collects both records before replacing any recipient.
The batch keeps slot indices stable until AEMNA can rank its new members
and update its elite moments. The receiver then continues its native search.

.. literalinclude:: ../examples/51_batch_migration.py
   :language: python
