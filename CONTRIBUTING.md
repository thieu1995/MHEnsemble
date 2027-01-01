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

Use a focused pull request with runnable examples and citations for scientific changes. Report costs and negative results. For releases update the version, citation, changelog, project links and release notes together. Install the wheel into a clean environment and run the quick start outside the checkout.

Develop on `dev/0.1.1`. Commit each completed feature separately with its
tests, documentation and runnable example. Register exact optimizer classes
only after checking their native lifecycle, per-slot memory and state after
an interrupted epoch. Update the compatibility guide in the same commit.

## Online documentation

Read the Docs builds the [latest guide](https://mhensemble.readthedocs.io/en/latest/)
from `main` using `.readthedocs.yaml` and the `docs` extra. The `stable`
alias tracks the release tag. Check both after publishing. Build with
`python -m sphinx -W -E -b html docs docs/_build/html` to check references
and include all source files.

For a new example, add its description to `examples/README.md`. Embed the
script in the appropriate chapter with `literalinclude` and give it a
unique `:name:` such as `example-01-quickstart`. Link to the label and the
individual file from `docs/examples.rst`. Run `python -m pytest tests/test_online_docs.py`
with the docs extra installed to check the rendered HTML and downloads.

## Release verification

Pull requests, pushes to main and manual dispatches build and verify
distributions. The `v0.1.1` tag in the upstream repository also creates
the GitHub release and publishes those same files to PyPI. Check the
tag filter and release job condition together for each new version.
Verify the documentation URLs in the wheel metadata and check the tag
matches the version. The GitHub release includes the wheel, source
distribution and SHA-256 checksums.

The Trusted Publisher uses owner `thieu1995`, repository `MHEnsemble`,
workflow `release.yml` and environment `pypi`. Only the PyPI job can
request an OIDC token. Keep credentials out of the repository.

If publishing fails, inspect the failed job and check existing PyPI files
before retrying. Re-run only the failed job to reuse the verified files.
Keep published tags and archives immutable, including the separate
GitHub and PyPI tags for the initial 0.1.0 release.
