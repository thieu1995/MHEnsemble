# Changelog

## 📖 0.1.1 · 2027-01-01

### 🌐 Online documentation

- Published the [user guide](https://mhensemble.readthedocs.io/en/latest/) on Read the Docs with a searchable [API reference](https://mhensemble.readthedocs.io/en/latest/api.html), source links and a separate guide for each ensemble.
- Added an [index of all 69 examples](https://mhensemble.readthedocs.io/en/latest/examples.html). Each entry opens the code in its chapter and offers the individual Python file.
- Added worked examples for maximization, matched budgets, OPFUNU benchmarks and ENOPPY gear design.

### 🔗 Project links

- Linked the README, PyPI and release notes directly to the online manual. Added matching clickable badges to the README and documentation home page.
- Added automated checks for links, code anchors and script downloads. The optimizers, ensemble algorithms and public Python interfaces are unchanged.

## 🚀 0.1.0 · 2027-01-01

The first release of MHEnsemble brings nine ways to coordinate single-objective optimizers under a shared evaluation budget. Requires Python 3.10+ and MEALPY 3.2.0.

[Release notes](RELEASE.md) · [Example catalog](examples/README.md) · [Compatibility guide](docs/compatibility.rst)

### ✨ Ensemble strategies

- **IndependentEnsemble** runs multiple configurations or optimizer families with uniform or weighted budgets.
- **WeightedEnsemble** evaluates a combined candidate and retains the best observation across all searches.
- **SequentialEnsemble** chains optimizers, transfers selected solutions and forwards unused calls when a stage stops early.
- **StackingEnsemble** refines elite populations, optimizes mixture weights, combines variable blocks or searches from a shared archive.
- **CooperativeEnsemble** and **IslandEnsemble** share evaluated solutions across populations with configurable migration, replacement and acceptance policies.
- **AdaptiveEnsemble**, **BanditEnsemble** and **LearnedEnsemble** allocate calls using observed progress, online rewards or a fitted selection model.

### 🧩 MEALPY integration

- Added stateful execution for 398 exact single-objective optimizer classes, including variants. The [portfolio examples](docs/portfolios.rst) cover swarms, evolutionary algorithms, nested populations, cooperative subspaces, surrogate models, local searches and adaptive population sizes.
- Preserved optimizer-specific state during migration, including particle velocities, personal bests, trial counters, learning flags and historical parameter memories.
- Added explicit transfer after native initialization for DevTPO, OriginalCLCO and OriginalPSS. Preserved completed observations when a black-box search stops during a population update.
- Added dedicated handling for ACO permutations and BSPGA binary strings, plus a separate multitask adapter for both MFEA variants.
- Exposed a read-only registry of qualified class names. Rejected `GWO.DS_GWO` because MEALPY 3.2.0 supplies no native evolution step for it.

### ⚡ Parallel search and migration

- Added parallel base searches for independent, weighted and stacking ensembles with individual quotas. Reserved initialization and warm-up calls before scheduling further work.
- Added thread workers and persistent spawned processes for cooperative and island ensembles. The coordinator accounts for each objective call, including migrant re-evaluations and failed invocations.
- Added synchronous migration and asynchronous exchange with bounded messages per directed edge, local triggers and delivery statistics.
- Added deterministic publication, recording of completion-driven schedules and replay. Process workers report interrupted restart reasons and the seeds of failed searches.

### 💾 Checkpoints and reproducibility

- Added independent random streams for searches, transfer, topology, migration and allocation.
- Added in-memory continuation of interrupted initialization and native epochs. Replay checks the measured proposal sequence before reusing its observations.
- Added JSON checkpoints for all nine ensembles in deterministic single-worker runs. Ordered asynchronous islands also support checkpoints across concurrent threads or processes.
- Preserved the best completed observation and recorded actual call counts when a budget ends partway through a generation.

### 📊 Results and research tools

- Added an elite archive, per-optimizer contributions, convergence and diversity histories, allocation decisions and migration records.
- Added JSON and CSV export, optional DataFrame conversion and twelve plots covering convergence, resource use, migration, rewards, fitness and runtime.
- Added matched-budget benchmarks for individual optimizers and ensembles, paired comparisons, held-out selector evaluation and separate training-cost reporting.

### 👨‍💻 Developer tools and extensions

- Added interfaces for custom optimizers, aggregation, allocation, transfer, migration and repair policies.
- Added native-equivalence checks, external objective counters, migration-state checks and recovery scenarios for interrupted searches.
- Added GitHub Actions for Python 3.10–3.14, Sphinx API documentation, wheel and source builds, and release verification.

### 📚 Documentation and examples

- Added [69 runnable scripts](examples/README.md), including a [curve-fitting tutorial](docs/curve_fitting.rst) with separate training and held-out observations.
- Added practical guides to [execution and budgets](docs/execution.rst), [checkpoint recovery](docs/checkpoints.rst), [parallel islands](docs/island.rst) and [benchmarking](docs/benchmarking.rst).
