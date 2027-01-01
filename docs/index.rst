MHEnsemble
==========

**A Unified Python Framework for Ensemble, Cooperative, and Hybrid Metaheuristic Optimization**

.. container:: project-badges

   |release-badge| |pypi-badge| |python-badge| |docs-badge| |ci-badge|
   |build-badge| |date-badge| |contributors-badge| |license-badge|

Combine `MEALPY <https://mealpy.readthedocs.io/en/latest/>`_ optimizers
to minimize or maximize one objective. Set a shared evaluation budget,
choose how the searches cooperate and inspect the best measured solution
alongside the actual number of calls.

.. code-block:: sh

   python -m pip install mhensemble

.. container:: guide-links

   :doc:`First run <getting_started>`

   :doc:`69 examples <examples>`

   :doc:`API reference <api>`

   :doc:`Optimizer compatibility <compatibility>`

**Trying MHEnsemble for the first time?** Follow the :doc:`curve-fitting tutorial <curve_fitting>`
to compare independent and cooperative searches on the same observations.
Then :doc:`plot the results <visualization>` against the number of evaluations.

**Planning a longer experiment?** Choose an :doc:`execution mode <execution>`,
learn how to :doc:`resume from a checkpoint <checkpoints>` and set up a
:doc:`matched-budget comparison <benchmarking>`.

.. toctree::
   :caption: Getting started
   :maxdepth: 1

   getting_started
   curve_fitting
   examples
   foundations

.. toctree::
   :caption: Ensemble strategies
   :maxdepth: 1

   independent
   weighted
   sequential
   stacking
   cooperative
   island
   adaptive
   bandit
   learned

.. toctree::
   :caption: Running experiments
   :maxdepth: 1

   execution
   checkpoints
   visualization
   benchmarking
   portfolios

.. toctree::
   :caption: Reference
   :maxdepth: 1

   api
   extensions
   compatibility
   research

Project links
-------------

`GitHub <https://github.com/thieu1995/MHEnsemble>`_ · `PyPI <https://pypi.org/project/mhensemble/>`_ ·
`Changelog <https://github.com/thieu1995/MHEnsemble/blob/main/CHANGELOG.md>`_ ·
`Report an issue <https://github.com/thieu1995/MHEnsemble/issues>`_ ·
`How to cite <https://github.com/thieu1995/MHEnsemble/blob/main/CITATION.cff>`_

.. |release-badge| image:: https://img.shields.io/github/v/release/thieu1995/MHEnsemble.svg?logo=github&color=yellow
   :alt: GitHub release
   :target: https://github.com/thieu1995/MHEnsemble/releases
   :height: 20px

.. |pypi-badge| image:: https://img.shields.io/pypi/v/mhensemble.svg?logo=pypi&logoColor=white
   :alt: PyPI version
   :target: https://pypi.org/project/mhensemble/
   :height: 20px

.. |python-badge| image:: https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white
   :alt: Python 3.10 and later
   :target: https://mhensemble.readthedocs.io/en/latest/getting_started.html
   :height: 20px

.. |docs-badge| image:: https://readthedocs.org/projects/mhensemble/badge/?version=latest
   :alt: Documentation status
   :target: https://mhensemble.readthedocs.io/en/latest/
   :height: 20px

.. |ci-badge| image:: https://github.com/thieu1995/MHEnsemble/actions/workflows/ci.yml/badge.svg?branch=main
   :alt: Tests and documentation
   :target: https://github.com/thieu1995/MHEnsemble/actions/workflows/ci.yml
   :height: 20px

.. |build-badge| image:: https://github.com/thieu1995/MHEnsemble/actions/workflows/release.yml/badge.svg?branch=main
   :alt: Build and release
   :target: https://github.com/thieu1995/MHEnsemble/actions/workflows/release.yml
   :height: 20px

.. |date-badge| image:: https://img.shields.io/github/release-date/thieu1995/MHEnsemble.svg
   :alt: Release date
   :target: https://github.com/thieu1995/MHEnsemble/releases/latest
   :height: 20px

.. |contributors-badge| image:: https://img.shields.io/github/contributors/thieu1995/MHEnsemble.svg
   :alt: Contributors
   :target: https://github.com/thieu1995/MHEnsemble/graphs/contributors
   :height: 20px

.. |license-badge| image:: https://img.shields.io/badge/License-MIT-yellow.svg
   :alt: MIT license
   :target: https://github.com/thieu1995/MHEnsemble/blob/main/LICENSE
   :height: 20px
