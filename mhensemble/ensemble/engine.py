"""Shared mechanics for advancing optimizer portfolios at safe boundaries."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import ClassVar

from ..adapters import MealpyStepAdapter
from ..core.archive import Candidate
from ..core.base import Portfolio, Run
from ..core.budget import allocate


@dataclass
class IterativeEnsemble(Portfolio):
    """Select native epoch continuation or explicitly restarted solves."""

    execution_mode: str = field(default="stateful", kw_only=True)
    modes: ClassVar[tuple] = ("stateful", "restart")


class Engine:
    """Advance one optimizer at a time. The shared budget remains a hard ceiling."""

    def __init__(self, run: Run, limits=None):
        self.run = run
        self.slots = {name: i % run.workers for i, name in enumerate(run.names)}
        self.completed = dict.fromkeys(run.names, False)
        self.limits = limits or {k: run.budget.limit for k in run.names}
        self.stateful = run.config.execution_mode == "stateful"
        self.steps = {}
        self.restart_setup = {k: 0 for k in run.names}
        if self.stateful:
            self.steps = {k: MealpyStepAdapter(a) for k, a in run.adapters.items()}
            sizes = [a.initialization_cost for a in self.steps.values()]
            if limits is None and run.budget.limit < sum(sizes):
                # No full round fits. Reserve one call per arm when possible
                # and split the rest in proportion to unfilled population slots.
                minimum = int(run.budget.limit >= len(sizes))
                parts = allocate(run.budget.limit, [size - minimum for size in sizes], minimum)
                self.limits = dict(zip(run.names, parts.tolist(), strict=True))
                run.metadata["partial_initialization"] = True
        else:
            for k, adapter in run.adapters.items():
                run.validate_transfer(adapter)
                if not adapter.supports_starts:
                    self.restart_setup[k] = MealpyStepAdapter(adapter).initialization_cost
        self.initial = {
            k: min(self.steps[k].initialization_cost, self.limits[k]) if self.stateful else 0
            for k in run.names
        }

    def active(self) -> list[str]:
        """Drop exhausted, failed and completed arms."""
        return [k for k in self.run.names if self.eligible(k)]

    def eligible(self, name: str) -> bool:
        """Check one island at a boundary where no work on it is in flight."""
        return (
            not self.run.budget.reason
            and name not in self.run.failed
            and self.run.count(name) < self.limits[name]
            and self.live(name)
        )

    def live(self, name: str) -> bool:
        """Return whether the native search can still initialize or advance."""
        return (
            not self.stateful
            or self.steps[name].model is None
            or not self.steps[name].is_terminated()
        )

    @contextmanager
    def migration_batch(self, name: str):
        """Keep target indices stable and publish the sorted population at batch end."""
        if self.stateful and not self.run.budget.reason:
            with self.steps[name].migration_batch():
                yield
            self.run.population[name] = self.steps[name].get_population()
        else:
            yield

    def inject(self, name: str, point: Candidate, index: int, reevaluate: bool) -> Candidate | None:
        """Install one migrant and read the actual occupant of the destination slot."""
        step = self.steps[name]
        if step.is_terminated() or not step.inject_solutions(
            [point], [index], reevaluate=reevaluate
        ):
            return None
        return step.get_member(index)

    def advance_island(self, name: str, interval: int, initialize: bool) -> int:
        """Advance a single native epoch or a fresh restart interval."""
        if initialize:
            return self.advance(name, self.initial[name], epochs=0)
        size = self.run.adapters[name].pop_size
        amount = size if self.stateful else size * (interval + 1) + self.restart_setup[name]
        return self.advance(name, amount, epochs=1)

    def advance(
        self, name: str, amount: int, *, epochs: int | None = None, reserve: int = 0
    ) -> int:
        """Advance by epochs or until meeting a soft call target at an epoch boundary."""
        r = self.run
        self.completed[name] = False
        before = r.count(name)
        if self.stateful and self.steps[name].model is None and r.workers == 1:
            # Some initializers spend additional calls on trials or local search.
            pending = sum(
                self.initial[k]
                for k, step in self.steps.items()
                if k != name and step.model is None and k not in r.failed
            )
            reserve = max(reserve, pending)
        ceiling = min(self.limits[name], before + r.budget.remaining - reserve)
        amount = min(amount, ceiling - before)
        if amount <= 0:
            return 0
        completed = 0
        if not self.stateful:
            pop = r.population.get(name)
            r.search(name, amount, pop or None)
        else:
            adapter = self.steps[name]
            adapter.ceiling = ceiling
            try:
                with r.segment(name, amount, "initialize" if adapter.model is None else "step"):
                    if adapter.model is None:
                        adapter.initialize(
                            evaluator=r.ev,
                            name=name,
                            seed=r.seed(name),
                            ceiling=ceiling,
                            save_population=r.config.save_population,
                        )
                        if adapter.interrupted:
                            r.metadata["partial_initialization"] = True
                    if epochs is not None:
                        completed = adapter.run_steps(epochs)
                    else:
                        while r.count(name) - before < amount and adapter.step():
                            completed += 1
                    r.observe(name, adapter.get_population())
            finally:
                adapter.ceiling = self.limits[name]
        # Pairwise selection can finish an epoch without proposing a trial on ties.
        if (
            not completed
            and r.count(name) == before
            and name not in r.failed
            and not r.budget.reason
        ):
            raise RuntimeError(f"{name} made no evaluations in a scheduled interval")
        used = r.count(name) - before
        self.completed[name] = bool(completed if self.stateful else used) and name not in r.failed
        return used

    def finish(self) -> None:
        """Close initialized native histories exactly once."""
        for name, adapter in self.steps.items():
            if name not in self.run.failed:
                adapter.finalize()
