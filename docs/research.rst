Research context
================

These strategies adapt ideas to a scalar objective and a measured call
budget. They do not reproduce any complete published ensemble.

* The search-configuration taxonomy in
  `Ensemble strategies for population-based optimization algorithms – A survey <https://www.sciencedirect.com/science/article/pii/S2210650217300445>`_
  motivates making aggregation and allocation independent choices.
* Vrugt and Robinson's `Improved evolutionary optimization from genetically adaptive multimethod search <https://doi.org/10.1073/pnas.0610471104>`_
  combines information sharing and adaptive offspring creation. Our
  exchange operators work with evaluated points from separate populations.
* `Ensemble of differential evolution variants <https://doi.org/10.1016/j.ins.2017.09.053>`_
  uses measured progress per evaluation for competition among variants.
  Here whole optimizers compete for calls.
* `A supervised parallel optimisation framework for metaheuristic algorithms <https://doi.org/10.1016/j.swevo.2023.101445>`_
  motivates a separate supervisor for heterogeneous optimizers.
* Baudiš and Pošík discuss UCB policies in
  `Online Black-box Algorithm Portfolios for Continuous Optimization <https://pasky.or.cz/sci/cocopf-opt13/optpf-extended.pdf>`_.
  See also `Finite-time Analysis of the Multiarmed Bandit Problem <https://people.eecs.berkeley.edu/`russell/classes/cs294/s11/readings/Auer%2Bal%3A2002.pdf>`_
  and `On upper-confidence bound policies for switching bandit problems <https://researchportal.ip-paris.fr/en/publications/on-upper-confidence-bound-policies-for-switching-bandit-problems/>`_.
* `Thierens on adaptive operator selection <https://gpbib.cs.ucl.ac.uk/gecco2005/docs/p1539.pdf>`_
  contrasts probability matching and pursuit of a leading operator.
* `To Switch or not to Switch <https://arxiv.org/abs/2302.09075>`_
  motivates using trajectory summaries to inform switching. MHEnsemble
  predicts observed next-interval progress with a user-provided model.

Architectural references
------------------------

The runtime contract follows the installed
`MEALPY 3.2.0 wheel <https://pypi.org/project/mealpy/3.2.0/>`_. See also the
`project repository <https://github.com/thieu1995/mealpy>`_ and
`MEALPY documentation <https://mealpy.readthedocs.io/>`_.
`Nevergrad <https://facebookresearch.github.io/nevergrad/optimization.html>`_
and `pymoo <https://www.pymoo.org/algorithms/usage.html>`_ illustrate external
evaluation and iteration control. `PyGMO <https://esa.github.io/pygmo2/archipelago.html>`_
separates topology, migration selection and replacement.
`Scikit-learn stacking <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingRegressor.html>`_
illustrates named base estimators and a final estimator. These projects are
design references. No optimizer backend for them is bundled.
