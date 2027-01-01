MHEnsemble 0.1.0 is the first public release of a Python framework for combining single-objective optimizers under one evaluation budget. It targets Python 3.10 and later and uses unmodified MEALPY 3.2.0.

### Start here

Install the wheel attached to this release in a virtual environment.

```sh
python -m pip install ./mhensemble-0.1.0-py3-none-any.whl
python -c "import mhensemble, mealpy; print(mhensemble.__version__, mealpy.__version__)"
```

Open `index.html` in the extracted documentation archive. The [quick start](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/01_quickstart.py) solves a bounded Sphere problem. The [curve-fitting tutorial](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/68_curve_fitting.py) compares independent and cooperative searches on held-out sensor readings. The [example catalog](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/examples/README.md) lists the optional dependencies and run commands.

### What is included

- Nine strategies cover independent search, aggregation, sequential transfer, stacking, cooperation, islands, adaptive allocation, bandit selection and learned selection.
- An evaluation ledger includes initialization, restart, refinement and migrant re-evaluation costs. Results expose per-optimizer counts, histories and descriptive contribution metrics.
- The stateful registry covers 398 exact MEALPY classes, including variants. The separate multitask adapter handles two MFEA variants.
- Cooperative and island searches support threads and persistent processes. Asynchronous migration can publish in deterministic order or record a schedule for later replay.
- Data-only checkpoints support all nine ensembles in deterministic serial runs and ordered asynchronous islands on multiple workers.

### Compatibility and reproducibility

Use a deterministic objective, keep the same software versions and worker count, and record the full budget and seed. Arrival-driven asynchronous results can change with worker latency. Replay spends a fresh evaluation budget. Checkpoint recovery reuses verified measurements and reconstructs the search state. Stochastic or time-dependent objectives require separate experimental controls.

See the [compatibility guide](https://github.com/thieu1995/MHEnsemble/blob/v0.1.0/docs/compatibility.rst) for encoding restrictions, supported classes and remaining limitations. The source distribution includes tests, examples, benchmarks and Sphinx sources. Verify the three attached archives against `SHA256SUMS`.
