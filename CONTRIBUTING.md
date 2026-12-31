# Contributing

Install the checkout with `python -m pip install -e '.[dev]'` in a virtual environment. Reproduce an issue with optimizer parameters, seed, objective, direction, versions and actual call count. Exclude confidential data.

```sh
ruff check .
ruff format --check .
python -m pytest --cov=mhensemble --cov-report=term-missing
MPLBACKEND=Agg python examples/18_visualization.py
python -m sphinx -W -b html docs docs/_build/html
python -m build
python -m twine check --strict dist/*
```

Keep integration inside MHEnsemble. Add an external counter test for each new evaluation path. A new stateful registration needs seeded comparisons against an unmodified PyPI release, including population, random streams, memory, objective counts, convergence and migration tests. Describe additional assumptions in the compatibility guide.

Use a focused pull request with runnable examples and citations for scientific changes. Report costs and negative results. For local releases update version, citation and changelog together. Install the wheel into a new environment and run the quick start outside the checkout. The manual release workflow uploads workflow artifacts for review.

Develop on `dev/0.1.0`. Commit each completed feature separately with its
tests, documentation and runnable example. Register exact optimizer classes
only after checking their native lifecycle, per-slot memory and state after
an interrupted epoch. Update the compatibility guide in the same commit.
