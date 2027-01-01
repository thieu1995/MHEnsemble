"""Two-level refinement in decision space or in a latent combination space."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from mealpy import FloatVar, Problem

from ..adapters.base import make_adapter
from ..aggregation import simplex
from ..core.archive import diverse
from ..core.base import BaseEnsemble, Run
from ..core.budget import integer
from ..core.problem import continuous
from .basic import base_search


@dataclass
class StackingEnsemble(BaseEnsemble):
    """Use elite starts, archive refinement or a bounded weight-space optimizer."""

    base_optimizers: Any
    final_optimizer: Any
    stacking_strategy: str = "elite_population"
    top_k: int = 5
    base_budget_ratio: float = 0.7
    reserve: int | None = None
    deduplicate: bool = True
    blocks: int | Sequence[Sequence[int]] = 2
    random_blocks: bool = False
    block_mode: str = "weighted"
    budget_ratios: Sequence[float] | None = None
    min_budget: int = 0
    redistribute: bool = True
    parallel: ClassVar[bool] = True

    @property
    def optimizers(self):
        return self.base_optimizers

    def _groups(self, run: Run) -> list:
        d = run.problem.n_dims
        if self.stacking_strategy == "weights":
            return [np.arange(d)]
        if self.block_mode not in ("weighted", "selection"):
            raise ValueError("Use weighted or selection block_mode")
        if isinstance(self.blocks, int):
            if not 1 <= self.blocks <= d:
                raise ValueError("Number of blocks must lie between 1 and n_dims")
            ids = run.transfer.permutation(d) if self.random_blocks else np.arange(d)
            return list(np.array_split(ids, self.blocks))
        groups = [list(group) for group in self.blocks]
        if not all(groups) or sorted(sum(groups, [])) != list(range(d)):
            raise ValueError("Blocks must partition all coordinate indices exactly once")
        return groups

    def _optimize(self, run: Run) -> None:
        integer(self.top_k, "top_k")
        if not 0 < self.base_budget_ratio < 1:
            raise ValueError("base_budget_ratio must be strictly between zero and one")
        if self.reserve is not None and integer(self.reserve, "reserve") >= self.max_evaluations:
            raise ValueError("Reserve at least one evaluation for base search")
        latent = self.stacking_strategy in ("weights", "blocks")
        if latent and not continuous(run.problem):
            raise ValueError("Weight-space and block stacking require FloatVar")
        if not latent and self.stacking_strategy not in ("elite_population", "archive"):
            raise ValueError("Unknown stacking_strategy")
        groups = self._groups(run) if latent else []
        final = make_adapter(self.final_optimizer)
        run.register("@final", final)
        total = self.max_evaluations
        amount = (
            total - self.reserve if self.reserve else max(1, int(total * self.base_budget_ratio))
        )
        if not latent and not final.supports_starts:
            raise ValueError("The second-level optimizer cannot accept starting solutions")
        base_search(run, amount, self.budget_ratios, self.min_budget, self.redistribute)
        if run.budget.reason or run.ev.best is None:
            return
        bests = run.incumbents()
        if latent:
            x = np.array([p.solution for p in bests])
            size = len(groups) * len(x)
            space = Problem(
                bounds=FloatVar(lb=(0.0,) * size, ub=(1.0,) * size),
                minmax=run.problem.minmax,
                log_to=None,
            )

            def transform(vector):
                weights = simplex(np.reshape(vector, (len(groups), len(x))))
                result = np.empty(x.shape[1])
                for w, block in zip(weights, groups, strict=True):
                    if self.stacking_strategy == "blocks" and self.block_mode == "selection":
                        result[block] = x[np.argmax(w), block]
                    else:
                        result[block] = w @ x[:, block]
                return result

            run.metadata["blocks"] = groups
            run.search(
                "@final", run.budget.remaining, adapter=final, space=space, transform=transform
            )
            return
        if self.stacking_strategy == "archive":
            pool = run.ev.archive.top()
        else:
            pool = []
            for best in bests:
                pop = sorted(
                    run.population.get(best.source, []), key=lambda p: run.ev.sign * p.fitness
                )
                choices = [best] + [p for p in pop if not np.array_equal(p.solution, best.solution)]
                pool.extend(choices[: self.top_k])
            pool.sort(key=lambda p: run.ev.sign * p.fitness)
            if self.deduplicate:
                unique = []
                for p in pool:
                    if not any(
                        np.allclose(p.solution, q.solution, rtol=0, atol=self.archive_tolerance)
                        for q in unique
                    ):
                        unique.append(p)
                pool = unique
        starts = diverse(pool, final.pop_size)
        run.search("@final", run.budget.remaining, starts, adapter=final)
