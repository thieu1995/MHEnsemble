"""Portable, data-only checkpoints for deterministic ensemble reconstruction."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np

from .budget import integer
from .result import serializable

if TYPE_CHECKING:
    from .base import BaseEnsemble, Run


class CheckpointPause(Exception):
    """Stop before the next requested measurement at an explicit pause boundary."""


def _encode(data: dict) -> bytes:
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _save(path: Path, data: dict) -> None:
    """Replace a checkpoint only after writing a complete, flushed JSON document."""
    digest = hashlib.sha256(_encode(data)).hexdigest()
    payload = _encode(dict(data=data, sha256=digest))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".mhensemble-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load(path: Path) -> dict:
    try:
        document = json.loads(path.read_bytes())
        data = document["data"]
        if (
            not isinstance(data, dict)
            or document["sha256"] != hashlib.sha256(_encode(data)).hexdigest()
        ):
            raise ValueError("Checkpoint integrity check failed")
        if data["format"] != "mhensemble-1" or data["status"] != "paused":
            raise ValueError("Expected a paused MHEnsemble checkpoint")
        if not isinstance(data["measurements"], list) or not data["measurements"]:
            raise ValueError("Missing checkpoint measurements")
        integer(data["entropy"], "checkpoint entropy", 0)
        return data
    except (KeyError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid checkpoint document") from exc


def _plan(run: "Run") -> dict:
    """Describe the numerical environment without including executable objects."""
    meta = run.metadata
    problem = run.problem
    settings = {
        k: meta[k]
        for k in ("python", "mealpy", "mhensemble", "ensemble", "parameters", "optimizers")
    }
    settings.update(
        numpy=np.__version__,
        names=run.names,
        minmax=problem.minmax,
        lb=problem.lb,
        ub=problem.ub,
        bounds=[
            (type(b).__module__, type(b).__qualname__, b.n_vars, getattr(b, "valid_set", None))
            for b in problem.bounds
        ],
    )
    return serializable(settings)


class CheckpointJournal:
    """Rebuild a controller from ordered measurements, then switch to live evaluation."""

    def __init__(
        self, config: "BaseEnsemble", path, objective_id, pause_after, interval, resume: bool
    ):
        if config.n_jobs != 1 or getattr(config, "parallel_backend", "thread") != "thread":
            raise ValueError("Checkpoints require n_jobs=1 and the thread backend")
        if config.max_time is not None or config.error_policy != "raise":
            raise ValueError("Checkpoints require max_time=None and error_policy='raise'")
        if not isinstance(objective_id, str) or not objective_id.strip():
            raise ValueError("Supply a stable objective_id identifying the objective and its data")
        self.path = Path(path)
        if not resume and self.path.exists():
            raise FileExistsError("Checkpoint already exists. Use resume or choose a new path")
        self.objective_id = objective_id
        self.saved = _load(self.path) if resume else None
        if self.saved is not None and self.saved.get("objective_id") != objective_id:
            raise ValueError("Checkpoint objective_id does not match")
        self.entropy = self.saved["entropy"] if resume else config.seed
        self.rows = self.saved["measurements"] if resume else []
        self.restored = len(self.rows)
        self.pause_after = None if pause_after is None else integer(pause_after, "pause_after")
        if (
            self.pause_after is not None
            and not self.restored < self.pause_after < config.max_evaluations
        ):
            raise ValueError("pause_after must exceed restored calls and be below max_evaluations")
        self.interval = None if interval is None else integer(interval, "checkpoint_interval")
        self.plan = None
        self.index = 0

    def _write(self, status: str, pending: list | None) -> None:
        _save(
            self.path,
            dict(
                format="mhensemble-1",
                status=status,
                plan=self.plan,
                entropy=self.entropy,
                objective_id=self.objective_id,
                pending=pending,
                measurements=self.rows,
            ),
        )

    def before(self, name: str, x: np.ndarray, provenance: tuple) -> float | None:
        """Verify source, repaired coordinates and migration provenance before reuse."""
        if self.plan is None:
            # Stacking registers the refiner immediately before running the base searches.
            self.plan = _plan(self.run)
            if self.saved and self.saved.get("plan") != self.plan:
                raise ValueError("Checkpoint configuration, versions or problem bounds differ")
        key = [name, x.tolist(), list(provenance)]
        if self.index < self.restored:
            row = self.rows[self.index]
            if not isinstance(row, list) or len(row) != 2 or row[0] != key:
                raise ValueError(f"Checkpoint replay diverged at call {self.index + 1}")
            fitness = row[1]
            if type(fitness) not in (float, int) or not np.isfinite(fitness):
                raise ValueError("Invalid checkpoint fitness")
            self.index += 1
            return float(fitness)
        if self.saved is not None:
            if self.saved.get("pending") != key:
                raise ValueError("Checkpoint replay diverged at the first unmeasured proposal")
            self.saved = None
        if self.index == self.pause_after:
            self._write("paused", key)
            raise CheckpointPause
        if self.interval and self.index > self.restored and self.index % self.interval == 0:
            self._write("paused", key)
        return None

    def append(self, name: str, x: np.ndarray, provenance: tuple, fitness: float) -> None:
        self.rows.append([[name, x.tolist(), list(provenance)], fitness])
        self.index += 1

    def execute(self, run: "Run") -> None:
        """Run to a safe pause, periodic recovery point or normal termination."""
        self.run = run
        self.entropy = int(run.metadata["entropy"])
        run.ev.journal = self
        try:
            run.config._optimize(run)
        except CheckpointPause:
            status = "paused"
        else:
            if self.saved is not None or self.index < self.restored:
                raise ValueError("Search ended before completing checkpoint replay")
            status = "finished"
            if self.rows:
                self._write(status, None)
        finally:
            run.ev.journal = None
        run.metadata["checkpoint"] = dict(
            status=status,
            objective_id=self.objective_id,
            restored_evaluations=self.restored,
            new_evaluations=self.index - self.restored,
        )
