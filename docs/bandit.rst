Bandit selection
================

Treat an optimizer as an arm. Each pull requests ``selection_interval``
calls. After ``warmup_pulls`` use ``epsilon_greedy``,
``decaying_epsilon_greedy`` (epsilon divided by square root of pulls),
``ucb1``, ``ucb_tuned``, ``sliding_window_ucb``, ``discounted_ucb``,
``softmax`` or ``thompson``. UCB1 uses
:math:`\bar r_i+\sqrt{c\log(t)/n_i}` with ``exploration_strength`` c.
Tuned UCB uses an empirical variance bound capped at 1/4.
Windowing retains the latest ``window`` global pulls. Discounting
multiplies effective counts and moments by ``discount`` per pull.

Choose ``reward`` from ``absolute``, ``relative``, ``per_evaluation``,
``binary``, ``global_best`` or ``rank`` (pairwise win fraction with half
credit for ties). For unbounded signals, ``normalization="saturating"``
maps gain g to :math:`g/(g+\mathrm{reward\_scale})`. Alternatives are
``clip`` after scaling and ``binary`` for a positive gain.
Thompson sampling draws a Bernoulli observation with probability equal
to the bounded reward and updates a Beta(1,1) prior.

Algorithm
---------

.. code-block:: text

   pull least-sampled eligible arms during warm-up
   compute indices or sample from the exploration policy
   advance one arm and measure actual objective progress
   normalize reward, update statistics, repeat

Interpretation and cost
-----------------------

The history reports rewards, decisions, pulls and estimated values.
``non_greedy_selections`` counts selections below the highest current
estimated mean after warm-up. Each decision costs O(K) plus the search
and population summaries. Reward distributions evolve with search.
Stationary regret guarantees do not automatically apply.

See :doc:`research` for the online portfolio and UCB studies and :doc:`api` for the full constructor.

Runnable examples
-----------------

.. literalinclude:: ../examples/11_bandit_ensemble.py
   :name: example-11-bandit-ensemble
   :language: python

The first pull for each optimizer uses the same protected reservations
as :doc:`adaptive`. A whole epoch may spend spare calls, but cannot
consume the other arms' first-pull targets. The reported
``metadata["bandit"]["warmup_truncated"]`` also flags partial
initialization or an incomplete requested warm-up.
