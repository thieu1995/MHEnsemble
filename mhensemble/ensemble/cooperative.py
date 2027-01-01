"""Synchronous island and shared-archive cooperation."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from ..core.base import Run, diversity
from ..core.budget import allocate, integer
from ..migration import replacement_index, select_migrants, topology_matrix
from .engine import Engine, IterativeEnsemble


@dataclass
class CooperativeEnsemble(IterativeEnsemble):
    """Exchange solutions from frozen snapshots between synchronous search rounds."""

    topology: Any = "fully_connected"
    migration_interval: int = 5
    migration_size: int = 1
    selection: str | Callable = "top_k"
    replacement: str | Callable = "only_if_better"
    sharing: str = "population"
    acceptance: Callable | None = None
    directed: bool | None = None
    edge_probability: float = 0.25
    stagnation: int | None = None
    diversity_threshold: float | None = None
    reevaluate: bool = False
    island_budgets: Sequence[int] | None = None
    parallel_backend: str = "thread"
    parallel: ClassVar[bool] = True

    def validate_parameters(self) -> None:
        """Validate execution before constructing or dispatching workers."""
        super().validate_parameters()
        if self.parallel_backend not in ("thread", "process"):
            raise ValueError("parallel_backend must be 'thread' or 'process'")

    def _migrate(self, engine: Engine, edges: np.ndarray, cycle: int, trigger: str) -> None:
        r = engine.run
        ev = r.ev
        active = engine.active()
        outgoing = {}
        for source in r.names:
            pop = r.population.get(source, [])
            if not pop or source in r.failed:
                continue
            if self.sharing == "global_best":
                pop = [ev.best] if source == ev.best.source else []
            elif self.sharing == "archive":
                pop = [p for p in ev.archive.top() if p.source == source]
            if pop:
                outgoing[source] = select_migrants(
                    pop, self.migration_size, self.selection, ev.sign, r.rng
                )
        for j, dest in enumerate(r.names):
            if r.budget.reason:
                break
            if dest not in active or not r.population.get(dest):
                continue
            with engine.migration_batch(dest):
                self._receive(engine, dest, edges[:, j], outgoing, cycle, trigger)

    def _receive(
        self,
        engine: Engine,
        dest: str,
        incoming: np.ndarray,
        outgoing: dict,
        cycle: int,
        trigger: str,
    ) -> None:
        """Assign each destination slot at most once across all incoming edges."""
        run = engine.run
        current = run.population[dest]
        available = set(range(len(current)))
        for i in np.flatnonzero(incoming):
            source = run.names[i]
            for point in outgoing.get(source, []):
                if not available or run.budget.reason or dest in run.failed:
                    return
                idx = replacement_index(
                    current, point, self.replacement, run.ev.sign, run.rng, available
                )
                if idx is not None and self.acceptance and not self.acceptance(point, current[idx]):
                    idx = None
                if idx is not None:
                    if engine.stateful:
                        if not engine.eligible(dest):
                            return
                        cost = (
                            run.segment(dest, 1, "migration") if self.reevaluate else nullcontext()
                        )
                        with cost:
                            member = engine.inject(dest, point, idx, self.reevaluate)
                            if member is None:
                                return
                        if dest in run.failed:
                            return
                        current[idx] = member
                    else:
                        current[idx] = replace(point, provenance=point.provenance + (source, dest))
                    available.remove(idx)
                    run.ev.credits[point.source]["accepted_migrants"] += 1
                if run.ev.record:
                    run.history.migrations.append(
                        dict(
                            cycle=cycle,
                            nfe=run.budget.nfe,
                            source=source,
                            destination=dest,
                            origin=point.source,
                            accepted=idx is not None,
                            index=idx,
                            fitness=point.fitness,
                            trigger=trigger,
                            provenance=point.provenance,
                        )
                    )

    def _optimize(self, run: Run) -> None:
        integer(self.migration_size, "migration_size")
        interval = integer(self.migration_interval, "migration_interval")
        if self.stagnation is not None:
            integer(self.stagnation, "stagnation")
        if self.diversity_threshold is not None and (
            not np.isfinite(self.diversity_threshold) or self.diversity_threshold < 0
        ):
            raise ValueError("diversity_threshold must be finite and nonnegative")
        if self.acceptance is not None and not callable(self.acceptance):
            raise ValueError("acceptance must be callable")
        if not callable(self.selection) and self.selection not in (
            "best",
            "top_k",
            "random",
            "tournament",
            "diverse",
            "fitness_distance",
        ):
            raise ValueError(f"Unknown migration selection {self.selection!r}")
        if not callable(self.replacement) and self.replacement not in (
            "worst",
            "random",
            "only_if_better",
            "most_similar",
            "diversity",
        ):
            raise ValueError(f"Unknown replacement {self.replacement!r}")
        if self.sharing not in ("population", "global_best", "archive"):
            raise ValueError("Choose population, global_best or archive sharing")
        edges = topology_matrix(
            self.topology,
            len(run.names),
            rng=run.topology,
            directed=self.directed,
            edge_probability=self.edge_probability,
        )
        run.metadata["topology"] = edges
        limits = None
        if self.island_budgets is not None:
            parts = [integer(b, "island budget") for b in self.island_budgets]
            if len(parts) != len(run.names) or sum(parts) > run.budget.limit:
                raise ValueError("Island budgets must match optimizer count and fit the global cap")
            limits = dict(zip(run.names, parts, strict=True))
        if self.parallel_backend == "process":
            from .processes import ProcessEngine

            engine = ProcessEngine(run, limits)
            session = engine.session()
        else:
            engine = Engine(run, limits)
            session = nullcontext()
        run.metadata["parallel_backend"] = self.parallel_backend
        if (self.n_jobs > 1 or self.parallel_backend == "process") and limits is None:
            # Every worker has a disjoint hard quota, even with unequal initial costs.
            surplus = run.budget.limit - sum(engine.initial.values())
            extra = allocate(surplus, np.ones(len(run.names)))
            engine.limits = {
                k: engine.initial[k] + int(q) for k, q in zip(run.names, extra, strict=True)
            }
        run.metadata["island_limits"] = engine.limits.copy()
        workers = ThreadPoolExecutor(max_workers=run.workers) if run.workers > 1 else nullcontext()
        with session:
            with workers as pool:
                self._rounds(engine, edges, interval, pool)
            engine.finish()

    def _rounds(
        self, engine: Engine, edges: np.ndarray, interval: int, pool: ThreadPoolExecutor | None
    ) -> None:
        """Join all workers at each boundary before reading populations or migrating."""
        run = engine.run

        def advance(names: list[str], epochs: int) -> None:
            def execute(name: str) -> int:
                size = run.adapters[name].pop_size
                amount = (
                    size if engine.stateful else size * (interval + 1) + engine.restart_setup[name]
                )
                return engine.advance(
                    name, amount if epochs else engine.initial[name], epochs=epochs
                )

            if pool is None:
                for name in names:
                    execute(name)
            else:
                list(pool.map(execute, names))

        if engine.stateful:
            advance(engine.active(), 0)
        cycle = stale = 0
        while active := engine.active():
            cycle += 1
            previous = run.ev.best
            advance(active, 1)
            if not engine.active():
                break
            stale = stale + 1 if previous and previous.fitness == run.ev.best.fitness else 0
            trigger = None
            if self.stagnation is not None and stale >= self.stagnation:
                trigger = "stagnation"
            elif self.diversity_threshold is not None and any(
                diversity(p) <= self.diversity_threshold for p in run.population.values() if p
            ):
                trigger = "diversity"
            elif not engine.stateful or cycle % interval == 0:
                trigger = "periodic"
            if trigger:
                self._migrate(engine, edges, cycle, trigger)
                stale = 0


@dataclass
class IslandEnsemble(CooperativeEnsemble):
    """Synchronous islands with a directed ring as the default communication graph."""

    topology: Any = "ring"
