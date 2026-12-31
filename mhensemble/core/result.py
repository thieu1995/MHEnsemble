"""Run records, safe interchange formats and plotting shortcuts."""

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from .archive import Candidate


def serializable(value: Any) -> Any:
    """Convert known data types to JSON values. Never pickle or call user objects."""
    if isinstance(value, (Candidate, EnsembleHistory, EnsembleResult)):
        return {
            f.name: serializable(getattr(value, f.name))
            for f in fields(value)
            if f.name != "context"
        }
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items() if isinstance(k, (str, int))}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return serializable(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.generic):
        scalar = value.item()
        return (
            serializable(scalar)
            if not isinstance(scalar, np.generic)
            else f"<{type(value).__name__}>"
        )
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return f"<{type(value).__name__}>"


@dataclass
class EnsembleHistory:
    """Event log indexed by objective calls, with optional population snapshots."""

    global_best: list[dict] = field(default_factory=list)
    individual: dict[str, list[dict]] = field(default_factory=dict)
    allocations: list[dict] = field(default_factory=list)
    migrations: list[dict] = field(default_factory=list)
    diversity: list[dict] = field(default_factory=list)
    selections: list[dict] = field(default_factory=list)
    aggregations: list[dict] = field(default_factory=list)
    populations: list[dict] = field(default_factory=list)


@dataclass
class EnsembleResult:
    """Best completed observation, actual costs and diagnostics for one solve."""

    solution: np.ndarray
    fitness: float
    minmax: str
    nfe: int
    runtime: float
    termination_reason: str
    optimizer_results: dict[str, Candidate]
    optimizer_contributions: dict[str, dict]
    optimizer_evaluations: dict[str, int]
    optimizer_runtimes: dict[str, float]
    history: EnsembleHistory
    archive: list[Candidate]
    seed: int | None
    metadata: dict

    @property
    def convergence(self) -> np.ndarray:
        """Best fitness after each completed objective call."""
        return np.array([event["fitness"] for event in self.history.global_best])

    @property
    def allocation_history(self) -> list:
        return self.history.allocations

    @property
    def diversity_history(self) -> list:
        return self.history.diversity

    @property
    def migration_history(self) -> list:
        return self.history.migrations

    def to_dict(self) -> dict:
        """Return data without executable objects or objective contexts."""
        return dict(serializable(self), convergence=self.convergence.tolist())

    def to_json(self, **kwargs) -> str:
        """Encode a portable JSON record."""
        return json.dumps(self.to_dict(), allow_nan=False, **kwargs)

    def to_dataframe(self):
        """Return a pandas table with one row per evaluation source."""
        import pandas as pd

        return pd.DataFrame.from_records(
            [
                dict(
                    optimizer=k,
                    nfe=n,
                    runtime=self.optimizer_runtimes[k],
                    fitness=self.optimizer_results[k].fitness
                    if k in self.optimizer_results
                    else None,
                    **self.optimizer_contributions[k],
                )
                for k, n in self.optimizer_evaluations.items()
            ]
        )

    def save(self, path: str | Path) -> None:
        """Save the full JSON record or a CSV per-source summary."""
        path = Path(path)
        if path.suffix.lower() == ".csv":
            self.to_dataframe().to_csv(path, index=False)
        else:
            path.write_text(self.to_json(indent=2), encoding="utf8")

    def summary(self) -> str:
        """Return a compact summary suitable for a run log."""
        return (
            f"{self.minmax} fitness={self.fitness:.8g}, nfe={self.nfe}, "
            f"runtime={self.runtime:.4f}s, stop={self.termination_reason}"
        )

    def plot_convergence(self, **kwargs):
        """Plot best fitness against calls."""
        from ..visualization import plot_convergence

        return plot_convergence(self, **kwargs)

    def plot_contributions(self, **kwargs):
        """Plot descriptive contributions."""
        from ..visualization import plot_contributions

        return plot_contributions(self, **kwargs)

    def plot_allocation(self, **kwargs):
        """Plot recorded allocation."""
        from ..visualization import plot_allocation

        return plot_allocation(self, **kwargs)

    def plot_diversity(self, **kwargs):
        """Plot population diversity."""
        from ..visualization import plot_diversity

        return plot_diversity(self, **kwargs)

    def plot_migration(self, **kwargs):
        """Plot migration counts."""
        from ..visualization import plot_migration

        return plot_migration(self, **kwargs)
