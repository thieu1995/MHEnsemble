Installation and first run
==========================

Use Python 3.10 or newer. Install the core package in the interpreter
that will run the experiment.

.. code-block:: sh

   python -m pip install "mhensemble==0.1.0"
   python -c "import mhensemble, mealpy; print(mhensemble.__version__, mealpy.__version__)"

The versions should be 0.1.0 and 3.2.0. Use
``python -m pip install "mhensemble[all]==0.1.0"`` for the optional
plotting, machine learning and benchmark packages. The wheel contains
the library. The source distribution and GitHub repository also contain
the examples, tests and Sphinx sources.

From a local checkout install the project with example dependencies.

.. code-block:: sh

   python -m venv .venv
   . .venv/bin/activate
   python -m pip install -e '.[all]'
   python examples/01_quickstart.py

On Windows PowerShell activate the virtual environment with
``.venv\Scripts\Activate.ps1``. In a notebook install into the active
kernel and restart it before the first import. Use a standalone script
for multiprocessing examples. See :doc:`curve_fitting` for a complete
experiment with two optimizers and a held-out test set.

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
are reserved. Bare names such as ``OriginalPSO`` resolve via MEALPY's
registry. Qualified names such as ``PSO.CL_PSO`` must appear in the
read-only ``mhensemble.adapters.STATEFUL_BY_NAME`` mapping. The same
qualified names work in :doc:`benchmarking`. Factories take
no arguments. Use constructor parameters or MEALPY's ``set_parameters``.
Arbitrary attribute edits after construction are outside the contract.

.. literalinclude:: ../examples/22_heterogeneous_ensemble.py
   :language: python

.. literalinclude:: ../examples/38_registered_names.py
   :language: python

Use ``get_params`` and ``set_params`` to inspect or update an ensemble.
Every solve resets run state. ``reset`` releases the saved result. A trained
selector remains a configuration input across solves.
