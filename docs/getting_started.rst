Installation and first run
==========================

Use Python 3.10 or newer. From a local checkout install the project with
example dependencies.

.. code-block:: sh

   python -m venv .venv
   . .venv/bin/activate
   python -m pip install -e '.[all]'
   python examples/01_quickstart.py

The core declares NumPy and MEALPY. MEALPY itself depends on SciPy,
Matplotlib, pandas and tqdm. MHEnsemble imports its own plotting, table,
statistical and learning integrations on demand. The ``ml`` extra installs
scikit-learn. Install ``dev`` for tests, Sphinx and packaging.

Define a problem
----------------

Provide an encoded vector objective and MEALPY bounds, or subclass
``mealpy.Problem`` and implement ``obj_func``. Use ``decode_solution`` inside
the objective for nontrivial encodings. Pass one variable or a list
of heterogeneous bounds. ``minmax`` controls selection and credit.

.. literalinclude:: ../examples/01_quickstart.py
   :language: python

The returned array is encoded. ``fitness`` is an actual finite observation.
``optimizer_results`` holds each source's best observation, which can differ
from a backend's last generation. ``save`` writes JSON by default or a
per-source CSV when the filename ends in ``.csv``.

Configure optimizers
--------------------

A sequence preserves order. Repeated unnamed classes receive suffixes such
as ``_2``. Explicit identifiers must be unique. Names beginning with ``@``
are reserved. Class names resolve via MEALPY's registry. Factories take
no arguments. Use constructor parameters or MEALPY's ``set_parameters``.
Arbitrary attribute edits after construction are outside the contract.

.. literalinclude:: ../examples/22_heterogeneous_ensemble.py
   :language: python

Use ``get_params`` and ``set_params`` to inspect or update an ensemble.
Every solve resets run state. ``reset`` releases the saved result. A trained
selector remains a configuration input across solves.
