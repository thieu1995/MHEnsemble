"""Synchronous and asynchronous island and shared-archive cooperation."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from ..core.base import Run, diversity
from ..core.budget import allocate, integer
from ..migration import MigrationPacket, replacement_index, select_migrants, topology_matrix
from .engine import Engine, IterativeEnsemble


@dataclass
class CooperativeEnsemble(IterativeEnsemble):
    """Exchange evaluated snapshots synchronously or at local search boundaries."""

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
    migration_mode: str = "synchronous"
    async_order: str = "arrival"
    async_schedule: Sequence[str] | None = None
    parallel: ClassVar[bool] = True

    def validate_parameters(self) -> None:
        """Validate execution before constructing or dispatching workers."""
        super().validate_parameters()
        if self.parallel_backend not in ("thread", "process"):
            raise ValueError("parallel_backend must be 'thread' or 'process'")

        if self.migration_mode not in ("synchronous", "asynchronous", "sync", "async"):
            raise ValueError("migration_mode must be 'synchronous' or 'asynchronous'")
        if self.async_order not in ("arrival", "deterministic", "record", "replay"):
            raise ValueError("async_order must be 'arrival', 'deterministic', 'record' or 'replay'")
        if self.async_order == "record" and not self.save_history:
            raise ValueError("Recording an asynchronous schedule requires save_history=True")
        if self.async_order == "replay":
            if (
                not isinstance(self.async_schedule, Sequence)
                or isinstance(self.async_schedule, str)
                or not self.async_schedule
                or not all(isinstance(k, str) for k in self.async_schedule)
            ):
                raise ValueError("Supply a nonempty async_schedule of optimizer names for replay")
        elif self.async_schedule is not None:
            raise ValueError("async_schedule requires async_order='replay'")
        if self.async_order != "arrival":
            if self.migration_mode not in ("asynchronous", "async"):
                raise ValueError("async_order requires asynchronous migration")
            if self.seed is None or self.max_time is not None:
                raise ValueError(
                    "Ordered asynchronous runs require an explicit seed and max_time=None"
                )

    def _packet(self, run: Run, source: str, cycle: int, trigger: str) -> MigrationPacket | None:
        """Select a frozen snapshot on the coordinator after the source has stopped writing."""
        pop = run.population.get(source, [])
        if not pop or source in run.failed:
            return None
        if self.sharing != "population":
            pop = run.ev.shared_candidates(source, archive=self.sharing == "archive")
        if not pop:
            return None
        points = select_migrants(pop, self.migration_size, self.selection, run.ev.sign, run.rng)
        if not points:
            return None
        return MigrationPacket(source, tuple(points), cycle, trigger, run.ev.visible_nfe)

    def _migrate(self, engine: Engine, edges: np.ndarray, cycle: int, trigger: str) -> None:
        r = engine.run
        active = engine.active()
        outgoing = [self._packet(r, name, cycle, trigger) for name in r.names]
        for j, dest in enumerate(r.names):
            if r.budget.reason:
                break
            if dest not in active or not r.population.get(dest):
                continue
            packets = [outgoing[i] for i in np.flatnonzero(edges[:, j]) if outgoing[i]]
            if packets:
                with engine.migration_batch(dest):
                    self._receive(engine, dest, packets)

    def _receive(
        self,
        engine: Engine,
        dest: str,
        packets: Sequence[MigrationPacket],
        destination_cycle: int | None = None,
    ) -> None:
        """Assign each destination slot at most once across all incoming edges."""
        run = engine.run
        current = run.population[dest]
        available = set(range(len(current)))
        for packet in packets:
            source = packet.source
            for point in packet.points:
                if self.async_order != "arrival" and engine.stateful and not engine.eligible(dest):
                    return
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
                    event = dict(
                        cycle=packet.cycle,
                        nfe=run.ev.visible_nfe,
                        source=source,
                        destination=dest,
                        origin=point.source,
                        accepted=idx is not None,
                        index=idx,
                        fitness=point.fitness,
                        trigger=packet.trigger,
                        provenance=point.provenance,
                    )
                    if destination_cycle is not None:
                        event.update(
                            source_cycle=packet.cycle,
                            destination_cycle=destination_cycle,
                            sent_nfe=packet.sent_nfe,
                        )
                    run.history.migrations.append(event)

    def _optimize(self, run: Run) -> None:
        if self.async_schedule is not None:
            unknown = set(self.async_schedule).difference(run.names)
            if unknown:
                raise ValueError(f"Unknown optimizer names in async_schedule: {sorted(unknown)}")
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
        asynchronous = self.migration_mode in ("asynchronous", "async")
        run.metadata["migration_mode"] = "asynchronous" if asynchronous else "synchronous"
        if (
            asynchronous or self.n_jobs > 1 or self.parallel_backend == "process"
        ) and limits is None:
            # Every worker has a disjoint hard quota, even with unequal initial costs.
            surplus = run.budget.limit - sum(engine.initial.values())
            extra = allocate(surplus, np.ones(len(run.names)))
            engine.limits = {
                k: engine.initial[k] + int(q) for k, q in zip(run.names, extra, strict=True)
            }
        run.metadata["island_limits"] = engine.limits.copy()
        with session:
            if asynchronous:
                from .asynchronous import AsynchronousMigration

                with ThreadPoolExecutor(max_workers=run.workers) as pool:
                    AsynchronousMigration(engine, edges, interval).execute(pool)
            else:
                workers = (
                    ThreadPoolExecutor(max_workers=run.workers)
                    if run.workers > 1
                    else nullcontext()
                )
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
                return engine.advance_island(name, interval, initialize=epochs == 0)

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
    """Independent islands with a directed ring as the default communication graph."""

    topology: Any = "ring"
