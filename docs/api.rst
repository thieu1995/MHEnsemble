API reference
=============

The following signatures and docstrings come from the installed source.

Ensembles
---------

.. autoclass:: mhensemble.BaseEnsemble
   :members:

.. autoclass:: mhensemble.IndependentEnsemble
   :members:

.. autoclass:: mhensemble.WeightedEnsemble
   :members:

.. autoclass:: mhensemble.SequentialEnsemble
   :members:

.. autoclass:: mhensemble.StackingEnsemble
   :members:

.. autoclass:: mhensemble.CooperativeEnsemble
   :members:

.. autoclass:: mhensemble.IslandEnsemble
   :members:

.. autoclass:: mhensemble.AdaptiveEnsemble
   :members:

.. autoclass:: mhensemble.BanditEnsemble
   :members:

.. autoclass:: mhensemble.LearnedEnsemble
   :members:

Data and budgets
----------------

.. autoclass:: mhensemble.EnsembleResult
   :members:

.. autoclass:: mhensemble.EnsembleHistory
   :members:

.. autoclass:: mhensemble.EliteArchive
   :members:

.. autoclass:: mhensemble.Candidate
   :members:

.. autoclass:: mhensemble.EvaluationBudget
   :members:

.. autoclass:: mhensemble.ObjectiveEvaluator
   :members:

Adapters
--------

.. autoclass:: mhensemble.adapters.OptimizerAdapter
   :members:

.. autoclass:: mhensemble.adapters.MealpyAdapter
   :members:

.. autoclass:: mhensemble.adapters.MealpyStepAdapter
   :members:

.. autoclass:: mhensemble.adapters.MealpyMultitaskStepAdapter
   :members:

.. autoclass:: mhensemble.adapters.Capabilities
   :members:

.. autofunction:: mhensemble.adapters.capabilities

Policies and diagnostics
------------------------

.. autofunction:: mhensemble.core.allocate

.. automodule:: mhensemble.aggregation
   :members:

.. automodule:: mhensemble.allocation
   :members:

.. automodule:: mhensemble.migration
   :members:

.. automodule:: mhensemble.analysis
   :members:

.. automodule:: mhensemble.visualization
   :members:
