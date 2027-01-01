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

Use a focused pull request with runnable examples and citations for scientific changes. Report costs and negative results. For releases update the version, citation, changelog, versioned URLs and release notes together. Install the wheel into a clean environment and run the quick start outside the checkout.

Develop on `dev/0.1.0`. Commit each completed feature separately with its
tests, documentation and runnable example. Register exact optimizer classes
only after checking their native lifecycle, per-slot memory and state after
an interrupted epoch. Update the compatibility guide in the same commit.

## Release verification

The distribution workflow builds an sdist, wheel, zipped HTML manual
and SHA-256 checksums. Pull requests, main branch pushes and manual
dispatches only build and verify artifacts. Publishing is limited to the
explicitly configured tags in the upstream repository.

For 0.1.0, verify CI on the exact source revision and check that the
package version matches the intended tag. The `v0.1.0` tag identifies the
existing GitHub release. Its attached distributions and checksums stay
unchanged. The separate `pypi/0.1.0` tag builds the first PyPI upload
with a revised README and changelog. The workflow checks that this
revision descends from `v0.1.0`, that the Python package tree is identical
and that the wheel description matches the current README. The two builds
have different metadata and therefore different archive checksums.

Before the first PyPI upload, configure a [pending Trusted Publisher](https://pypi.org/manage/account/publishing/)
for project `mhensemble`, owner `thieu1995`, repository `MHEnsemble`,
workflow `release.yml` and environment `pypi`. Only the PyPI job can
request an OIDC token. Keep credentials out of the repository.

If publishing fails, inspect the failed job and check the existing
PyPI files before retrying. Re-run only the failed job for `pypi/0.1.0`
to reuse the verified artifacts with the updated description. Never move
a public tag or overwrite a distribution. For a subsequent version update
the release tag filters and job conditions in a reviewed change.
