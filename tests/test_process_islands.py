"""Exercise real spawned processes, including independent external call counts."""

import multiprocessing as mp
import os

import numpy as np
import pytest
from mealpy import GWO, PSS

from mhensemble import CooperativeEnsemble, IslandEnsemble
from mhensemble.core.base import WorkerLostError


class LoggedObjective:
    """Record every invocation on disk in one file per PID, independently of the ledger."""

    def __init__(self, directory, gate=None):
        self.directory = directory
        self.gate = gate
        self.started = False

    def __call__(self, x):
        if self.gate is not None and not self.started:
            self.started = True
            self.gate.wait(timeout=20)
        y = x @ x
        with (self.directory / f"{os.getpid()}.txt").open("a") as f:
            print(float(y), *map(float, x), file=f)
        return y


def check_log(directory, result):
    paths = list(directory.glob("*.txt"))
    assert not (directory / f"{os.getpid()}.txt").exists()
    rows = np.vstack([np.loadtxt(p, ndmin=2) for p in paths])
    assert len(rows) == result.nfe == sum(result.optimizer_evaluations.values())
    assert {int(p.stem) for p in paths} <= set(result.metadata["worker_pids"].values())
    assert result.fitness == (min if result.minmax == "min" else max)(rows[:, 0])
    assert any(r[0] == result.fitness and np.array_equal(result.solution, r[1:]) for r in rows)
    assert result.archive[0].fitness == result.fitness
    assert not set(result.metadata["worker_pids"].values()) & {p.pid for p in mp.active_children()}


def sphere(x):
    return x @ x


@pytest.mark.parametrize(
    ("cls", "mode", "sharing", "goal"),
    [
        (IslandEnsemble, "stateful", "population", "min"),
        (CooperativeEnsemble, "stateful", "archive", "max"),
        (IslandEnsemble, "restart", "global_best", "max"),
        (CooperativeEnsemble, "restart", "population", "min"),
    ],
)
def test_spawn_preserves_state_seeds_and_transfers(
    cls, mode, sharing, goal, models, problem, tmp_path
):
    quotas = [81, 95, 103]
    model = cls(
        {"first": models[0], "second": models[1], "third": lambda: GWO.OriginalGWO(20, 12)},
        execution_mode=mode,
        sharing=sharing,
        seed=9,
        island_budgets=quotas,
        max_evaluations=sum(quotas),
        migration_interval=1,
        migration_size=2,
        replacement="worst",
        reevaluate=True,
        save_population=True,
        acceptance=lambda p, q: True,
    )
    problem.update(obj_func=sphere, minmax=goal)
    serial = model.solve(problem)
    workers = min(2, os.cpu_count() or 1)
    problem["obj_func"] = LoggedObjective(tmp_path, mp.get_context("spawn").Barrier(workers))
    actual = model.set_params(n_jobs=2, parallel_backend="process").solve(problem)
    check_log(tmp_path, actual)
    assert len(list(tmp_path.glob("*.txt"))) == workers
    assert list(actual.optimizer_evaluations.values()) == quotas
    assert actual.metadata["seeds"] == serial.metadata["seeds"]
    assert actual.metadata.get("native_convergence") == serial.metadata.get("native_convergence")
    assert actual.migration_history and serial.migration_history == actual.migration_history
    np.testing.assert_array_equal(serial.solution, actual.solution)
    assert sum(e["used"] for e in actual.allocation_history) == actual.nfe
    for k in actual.optimizer_evaluations:
        assert serial.optimizer_results[k].fitness == actual.optimizer_results[k].fitness
        left = [p["population"] for p in serial.history.populations if p["source"] == k]
        right = [p["population"] for p in actual.history.populations if p["source"] == k]
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            np.testing.assert_array_equal(a, b)


def test_small_quota_and_single_process_isolation(models, problem, tmp_path):
    model = IslandEnsemble(
        models, n_jobs=1, parallel_backend="process", seed=1, max_evaluations=9, save_history=False
    )
    problem["obj_func"] = LoggedObjective(tmp_path)
    r = model.solve(problem)
    check_log(tmp_path, r)
    assert r.metadata["partial_initialization"]
    assert len(set(r.metadata["worker_pids"].values())) == 1
    assert r.optimizer_evaluations == r.metadata["island_limits"]
    assert r.nfe == 9 and not r.convergence.size and not r.migration_history


def test_native_restart_with_implicit_limits(problem, models, tmp_path):
    problem["obj_func"] = LoggedObjective(tmp_path)
    model = IslandEnsemble(
        [PSS.OriginalPSS(10, 12), models[0]],
        parallel_backend="process",
        n_jobs=2,
        native_transfer="inject",
        execution_mode="restart",
        seed=2,
        max_evaluations=191,
        migration_interval=1,
        replacement="worst",
    )
    r = model.solve(problem)
    check_log(tmp_path, r)
    assert r.optimizer_evaluations == r.metadata["island_limits"]
    assert r.metadata["native_transfers"]["OriginalPSS"][0]["installed"] == 12


def test_default_migration_reuses_fitness(problem, models, tmp_path):
    problem["obj_func"] = LoggedObjective(tmp_path)
    r = CooperativeEnsemble(
        models,
        parallel_backend="process",
        n_jobs=2,
        max_evaluations=120,
        seed=3,
        migration_interval=1,
        replacement="worst",
    ).solve(problem)
    check_log(tmp_path, r)
    assert any(m["accepted"] for m in r.migration_history)
    assert all(e["kind"] != "migration" for e in r.allocation_history)
    assert all(not row["provenance"] for row in r.history.global_best)
    assert r.nfe == 120


class FailFirst:
    def __init__(self):
        self.counter = mp.get_context("spawn").Value("i", 0)

    def __call__(self, x):
        with self.counter.get_lock():
            self.counter.value += 1
            if self.counter.value == 1:
                raise ValueError("first objective failure")
        return x @ x


@pytest.mark.parametrize("policy", ["skip", "raise"])
@pytest.mark.parametrize("mode", ["stateful", "restart"])
def test_worker_objective_error(models, problem, policy, mode):
    objective = FailFirst()
    problem["obj_func"] = objective
    model = CooperativeEnsemble(
        models,
        parallel_backend="process",
        n_jobs=2,
        max_evaluations=80,
        execution_mode=mode,
        error_policy=policy,
        seed=5,
    )
    if policy == "raise":
        with pytest.raises(RuntimeError, match="first objective failure"):
            model.solve(problem)
        assert model.result_ is None
    else:
        result = model.solve(problem)
        assert result.nfe == objective.counter.value
        assert len(result.metadata["errors"]) == 1
        assert result.termination_reason == "optimizer_error"
        assert len(result.history.global_best) == result.nfe - 1
        (failed,) = result.metadata["errors"]
        assert result.optimizer_evaluations[failed] == 1
        assert len(result.metadata["seeds"][failed]) == 1
        # The same root seed must recover the same stream even after a skipped failure.
        problem["obj_func"] = sphere
        clean = model.set_params(
            parallel_backend="thread",
            n_jobs=1,
            island_budgets=list(result.metadata["island_limits"].values()),
        ).solve(problem)
        assert result.metadata["seeds"] == clean.metadata["seeds"]


def disconnect(x):
    if mp.current_process().name.startswith("mhensemble-"):
        os._exit(11)
    raise AssertionError("Objective reached the parent")


def test_worker_loss_cannot_return_inaccurate_counts(models, problem):
    problem["obj_func"] = disconnect
    model = IslandEnsemble(models, parallel_backend="process", error_policy="skip")
    with pytest.raises(WorkerLostError, match="disconnected"):
        model.solve(problem)
    assert model.result_ is None


def test_incompatible_backend_and_objective(problem, models):
    model = IslandEnsemble(models)
    with pytest.raises(ValueError, match="parallel_backend"):
        model.set_params(parallel_backend="invalid")
    with pytest.raises(ValueError, match="picklable"):
        model.set_params(parallel_backend="process").solve(problem)
    assert not problem["obj_func"].calls
