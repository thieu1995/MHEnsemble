Installation and first run
==========================

Use Python 3.10 or newer. Install MHEnsemble from PyPI and check which
versions your interpreter sees.

.. code-block:: sh

   python -m pip install mhensemble
   python -c "import mhensemble, mealpy; print(mhensemble.__version__, mealpy.__version__)"

This guide covers MHEnsemble |release| with MEALPY 3.2.0. The core
installation is enough for the first example. Optional extras add
plotting and table support (``visualization``), learned selection
(``ml``) and OPFUNU and ENOPPY problems (``benchmark``). To run every
example, install all three together.

.. code-block:: sh

   python -m pip install "mhensemble[all]"

In a notebook, install into the active kernel and restart it before
the first import. For multiprocessing, save the example as a Python file
and keep the guarded main entry point. Browse :doc:`examples` by task
or follow the :doc:`curve_fitting` tutorial for a complete experiment.

Define a problem
----------------

Provide an encoded vector objective and MEALPY bounds, or subclass
``mealpy.Problem`` and implement ``obj_func``. Use ``decode_solution`` inside
the objective for nontrivial encodings. Pass one variable or a list
of heterogeneous bounds. ``minmax`` controls selection and credit.

.. literalinclude:: ../examples/01_quickstart.py
   :name: example-01-quickstart
   :language: python

The returned array is encoded. ``fitness`` is an actual finite observation.
``optimizer_results`` holds each source's best observation, which can differ
from a backend's last generation. ``save`` writes JSON by default or a
per-source CSV when the filename ends in ``.csv``.

Configure optimizers
--------------------

A sequence preserves order. Repeated unnamed classes receive suffixes such
as ``_2``. Explicit identifiers must be unique. Names beginning with ``@``
are reserved. Bare names such as ``OriginalPSO`` resolve via MEALPY's
registry. Qualified names such as ``PSO.CL_PSO`` must appear in the
read-only ``mhensemble.adapters.STATEFUL_BY_NAME`` mapping. The same
qualified names work in :doc:`benchmarking`. Factories take
no arguments. Use constructor parameters or MEALPY's ``set_parameters``.
Arbitrary attribute edits after construction are outside the contract.

.. literalinclude:: ../examples/22_heterogeneous_ensemble.py
   :name: example-22-heterogeneous-ensemble
   :language: python

.. literalinclude:: ../examples/38_registered_names.py
   :name: example-38-registered-names
   :language: python

Use ``get_params`` and ``set_params`` to inspect or update an ensemble.
Every solve resets run state. ``reset`` releases the saved result. A trained
selector remains a configuration input across solves.

Maximize a score
----------------

Set ``minmax`` to ``"max"`` when larger scores are better. In this
example every score is nonpositive, so a value closer to zero is better.
The known maximum occurs when all four coordinates equal one.

.. literalinclude:: ../examples/23_maximization.py
   :name: example-23-maximization
   :language: python
