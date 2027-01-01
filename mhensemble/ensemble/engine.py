"""Shared mechanics for synchronously advancing a portfolio."""

from dataclasses import dataclass, field
from typing import ClassVar

from ..adapters import MealpyStepAdapter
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
        if self.run.budget.reason:
            return []
        return [
            k
            for k in self.run.names
            if k not in self.run.failed
            and self.run.count(k) < self.limits[k]
            and (
                not self.stateful
                or self.steps[k].model is None
                or not self.steps[k].is_terminated()
            )
        ]

    def advance(
        self, name: str, amount: int, *, epochs: int | None = None, reserve: int = 0
    ) -> int:
        """Advance by epochs or until meeting a soft call target at an epoch boundary."""
        r = self.run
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
        return r.count(name) - before

    def finish(self) -> None:
        """Close initialized native histories exactly once."""
        for name, adapter in self.steps.items():
            if name not in self.run.failed:
                adapter.finalize()
