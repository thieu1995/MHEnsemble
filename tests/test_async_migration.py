"""Verify event-driven delivery, bounded pending traffic and measured budgets."""

import multiprocessing as mp
import os
from threading import get_ident, main_thread

import numpy as np
import pytest
from conftest import verify

from mhensemble import CooperativeEnsemble, IslandEnsemble


class GatedObjective:
    """Hold the first invocation until the other worker has published three times."""

    def __init__(self):
        ctx = mp.get_context("spawn")
        self.entered = ctx.Value("i", 0)
        self.release = ctx.Event()
        self.best = ctx.Value("d", float("inf"))

    def __call__(self, x):
        with self.entered.get_lock():
            self.entered.value += 1
            first = self.entered.value == 1
        if first and not self.release.wait(timeout=20):
            raise RuntimeError("The fast sender waited for the blocked island")
        value = x @ x
        with self.best.get_lock():
            self.best.value = min(value, self.best.value)
        return value


def check_messages(result):
    stats = result.metadata["asynchronous"]
    assert stats["sent"] == stats["delivered"] + stats["superseded"] + stats["expired"]
    assert stats["peak_pending"] <= np.count_nonzero(result.metadata["topology"])
    assert sum(a["used"] for a in result.allocation_history) == result.nfe
    assert sum(e["accepted"] for e in result.migration_history) == sum(
        c["accepted_migrants"] for c in result.optimizer_contributions.values()
    )
    for event in result.migration_history:
        assert event["source_cycle"] == event["cycle"] > 0
        assert 0 <= event["destination_cycle"] <= stats["cycles"][event["destination"]]
        assert event["sent_nfe"] <= event["nfe"] <= result.nfe


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="Two concurrent workers required")
@pytest.mark.parametrize("backend", ["thread", "process"])
@pytest.mark.parametrize(
    ("cls", "mode"), [(IslandEnsemble, "stateful"), (CooperativeEnsemble, "restart")]
)
def test_no_barrier_and_latest_snapshot_wins(problem, models, cls, mode, backend):
    objective = GatedObjective()
    problem["obj_func"] = objective
    senders = []

    def select(ranked, size, rng):
        assert get_ident() == main_thread().ident
        assert not ranked[0].solution.flags.writeable
        senders.append(ranked[0].source)
        if len(senders) == 3:
            objective.release.set()
        return ranked[:size]

    result = cls(
        models,
        execution_mode=mode,
        migration_mode="asynchronous",
        parallel_backend=backend,
        n_jobs=2,
        island_budgets=[120, 120],
        max_evaluations=240,
        migration_interval=1,
        replacement="worst",
        selection=select,
        migration_size=2,
        seed=5,
        reevaluate=True,
    ).solve(problem)
    assert len(set(senders[:3])) == 1 and objective.release.is_set()
    assert result.nfe == objective.entered.value == 240
    assert result.fitness == objective.best.value
    assert list(result.optimizer_evaluations.values()) == [120, 120]
    assert result.metadata["asynchronous"]["superseded"] >= 2
    first = next(e for e in result.migration_history if e["source"] == senders[0])
    assert first["source_cycle"] >= 3
    assert first["destination_cycle"] == (0 if mode == "stateful" else 1)
    assert first["accepted"]
    check_messages(result)


@pytest.mark.parametrize("mode", ["stateful", "restart"])
@pytest.mark.parametrize("cls", [CooperativeEnsemble, IslandEnsemble])
@pytest.mark.parametrize("sharing", ["population", "archive", "global_best"])
@pytest.mark.parametrize("workers", [1, 2])
def test_async_shared_ledger_and_snapshot_order(problem, models, cls, mode, sharing, workers):
    problem["minmax"] = "max"
    model = cls(
        models + [models[0]],
        sharing=sharing,
        execution_mode=mode,
        migration_mode="async",
        n_jobs=workers,
        max_evaluations=273,
        migration_interval=1,
        replacement="random",
        selection="random",
        migration_size=3,
        seed=11,
        reevaluate=True,
        save_population=True,
    )
    result = model.solve(problem)
    verify(result, problem, 273)
    assert result.nfe == 273 and result.optimizer_evaluations == result.metadata["island_limits"]
    assert result.metadata["migration_mode"] == "asynchronous"
    assert all(n > 0 for n in result.metadata["asynchronous"]["cycles"].values())
    check_messages(result)
    names = list(result.optimizer_evaluations)
    accepted = set()
    for event in result.migration_history:
        i, j = names.index(event["source"]), names.index(event["destination"])
        assert result.metadata["topology"][i, j]
        if event["accepted"]:
            key = (event["destination"], event["destination_cycle"], event["index"])
            assert key not in accepted
            accepted.add(key)
    if workers == 1:
        assert result.migration_history
        problem["obj_func"].calls.clear()
        repeat = model.solve(problem)
        np.testing.assert_array_equal(repeat.convergence, result.convergence)
        assert repeat.migration_history == result.migration_history


@pytest.mark.parametrize("mode", ["stateful", "restart"])
@pytest.mark.parametrize("budget", [1, 7, 21, 22, 26, 85])
def test_async_partial_initialization_and_final_slices(problem, models, mode, budget):
    result = IslandEnsemble(
        models,
        execution_mode=mode,
        n_jobs=2,
        migration_mode="asynchronous",
        max_evaluations=budget,
        migration_interval=1,
        replacement="worst",
        seed=4,
    ).solve(problem)
    verify(result, problem, budget)
    assert result.nfe == budget
    check_messages(result)
    if mode == "stateful" and budget <= 26:
        assert not result.migration_history
        assert sum(result.metadata["asynchronous"]["cycles"].values()) == 0


def test_restart_mail_expires_at_recipient_limit(problem, models):
    result = IslandEnsemble(
        models,
        execution_mode="restart",
        n_jobs=1,
        migration_mode="async",
        island_budgets=[20, 24],
        max_evaluations=44,
        migration_interval=1,
        seed=1,
    ).solve(problem)
    verify(result, problem, 44)
    check_messages(result)
    assert result.metadata["asynchronous"]["expired"] == 1
    assert not result.migration_history


@pytest.mark.parametrize("trigger", ["stagnation", "diversity"])
def test_source_trigger_and_one_way_exchange(problem, models, trigger):
    problem["obj_func"].fn = lambda x: 1.0
    options = dict(stagnation=2) if trigger == "stagnation" else dict(diversity_threshold=20)
    result = CooperativeEnsemble(
        models,
        migration_mode="async",
        migration_interval=50,
        topology=[[0, 1], [0, 0]],
        max_evaluations=221,
        acceptance=lambda a, b: False,
        replacement="worst",
        seed=1,
        **options,
    ).solve(problem)
    verify(result, problem, 221)
    check_messages(result)
    assert result.migration_history
    for e in result.migration_history:
        assert e["source"] == "OriginalPSO" and e["destination"] == "OriginalDE"
        assert e["trigger"] == trigger and not e["accepted"]
        if trigger == "stagnation":
            assert e["cycle"] % 2 == 0


def test_async_migration_failure_disables_only_recipient(models, problem):
    def objective(x):
        if get_ident() == main_thread().ident:
            raise ValueError("failed migrant")
        return x @ x

    problem["obj_func"] = objective
    result = IslandEnsemble(
        models,
        migration_mode="async",
        n_jobs=1,
        migration_interval=1,
        replacement="worst",
        seed=3,
        max_evaluations=157,
        reevaluate=True,
        error_policy="skip",
    ).solve(problem)
    assert result.termination_reason == "optimizer_error"
    assert len(result.metadata["errors"]) == 1
    assert sum(result.optimizer_evaluations.values()) == result.nfe
    assert any(a["stop"] == "error" and a["kind"] == "migration" for a in result.allocation_history)
    check_messages(result)


def test_no_history_still_accounts_for_migration(problem, models):
    r = IslandEnsemble(
        models,
        seed=3,
        migration_mode="async",
        save_history=False,
        migration_interval=1,
        max_evaluations=130,
        replacement="worst",
    ).solve(problem)
    assert not r.migration_history and r.nfe == len(problem["obj_func"].calls) == 130
    assert r.metadata["asynchronous"]["delivered"] > 0
    assert sum(c["accepted_migrants"] for c in r.optimizer_contributions.values()) > 0


def test_migration_mode_preflight(models, problem):
    with pytest.raises(ValueError, match="migration_mode"):
        CooperativeEnsemble(models, migration_mode="unrecognized", n_jobs=2).solve(problem)
    assert not problem["obj_func"].calls
