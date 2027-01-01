Mathematical foundations
========================

Let :math:`f:X\rightarrow\mathbb R` denote one scalar objective and
:math:`s=1` for minimization or :math:`s=-1` for maximization. A candidate
is compared by cost :math:`s f(x)`. After :math:`t` valid observations the
incumbent minimizes cost over that set. Ties retain a stable source
preference. Invalid or incomplete evaluations cannot produce incumbents.

For successive incumbent values :math:`a,b`, gain is
:math:`\Delta=\max(0,s(a-b))`. Relative gain divides by
:math:`\max(|a|,10^{-12})`. Efficiency divides by actual segment calls.
Local improvement measures an optimizer against its own past. Global
improvement measures it against the portfolio incumbent.

Cost accounting
---------------

With :math:`B` available calls, the sum of all source counts is at most
:math:`B`. The guides use :math:`K` searches, population sizes
:math:`P_i`, dimension :math:`d` and archive capacity :math:`A`.
Archive insertion can cost :math:`O(Ad + A\log A)` for duplicate checks
and sorting. A noncompetitive point can be rejected before scanning a
full archive. Recording stores scalar events per successful call and
shares immutable incumbent arrays until an improvement. Full population
snapshots are opt-in.

Allocation
----------

Reserve feasible lower bounds, distribute the residual proportionally,
respect upper bounds and round to integer quotas. Zero residual weights
fall back to equal shares. Only the global and explicit per-island ceilings
interrupt live state. Adaptive shares and selection intervals are
epoch-boundary targets. Compare runs at matched actual call counts.
