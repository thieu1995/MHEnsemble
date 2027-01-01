"""Publication order must govern archive decisions, history and migration."""

import multiprocessing as mp
import os

import numpy as np
import pytest
from conftest import verify
from mealpy import DE, GWO, PSO
from test_async_migration import check_messages

from mhensemble import CooperativeEnsemble, IslandEnsemble


def sphere(x):
    return x @ x


class InvertedLatency:
    """Hold one known first proposal until the peer has run five evaluations."""

    def __init__(self, first, block_first):
        ctx = mp.get_context("spawn")
        self.first = first
        self.block_first = block_first
        self.calls = ctx.Value("i", 0)
        self.waiting = ctx.Event()
        self.release = ctx.Event()

    def __call__(self, x):
        with self.calls.get_lock():
            self.calls.value += 1
            count = self.calls.value
        if count <= 6:
            if np.array_equal(x, self.first) == self.block_first and not self.waiting.is_set():
                self.waiting.set()
                if not self.release.wait(20):
                    raise RuntimeError("Islands were serialized")
            else:
                if not self.waiting.wait(20):
                    raise RuntimeError("Peer did not start")
                if count == 6:
                    self.release.set()
        return sphere(x)


def ordered(cls, mode, **kwargs):
    return cls(
        {"a": PSO.OriginalPSO(50, 10), "b": DE.OriginalDE(50, 12), "c": GWO.OriginalGWO(50, 18)},
        execution_mode=mode,
        island_budgets=[103, 137, 169],
        max_evaluations=409,
        seed=42,
        n_jobs=2,
        migration_mode="asynchronous",
        migration_interval=1,
        migration_size=2,
        replacement="random",
        selection="random",
        reevaluate=True,
        async_order="deterministic",
        save_population=True,
        **kwargs,
    )


def assert_same(a, b):
    assert a.fitness == b.fitness
    np.testing.assert_array_equal(a.solution, b.solution)
    np.testing.assert_array_equal(a.convergence, b.convergence)
    assert a.optimizer_evaluations == b.optimizer_evaluations
    assert a.optimizer_contributions == b.optimizer_contributions
    assert a.migration_history == b.migration_history
    assert a.allocation_history == b.allocation_history
    assert a.diversity_history == b.diversity_history
    assert a.history.individual == b.history.individual
    assert a.metadata["seeds"] == b.metadata["seeds"]
    for key in ("sent", "delivered", "superseded", "expired", "peak_pending", "cycles", "schedule"):
        assert a.metadata["asynchronous"][key] == b.metadata["asynchronous"][key]
    for x, y in zip(a.history.populations, b.history.populations, strict=True):
        assert (x["source"], x["nfe"]) == (y["source"], y["nfe"])
        np.testing.assert_array_equal(x["population"], y["population"])
    for x, y in zip(a.archive, b.archive, strict=True):
        assert (x.fitness, x.source, x.nfe, x.provenance) == (
            y.fitness,
            y.source,
            y.nfe,
            y.provenance,
        )
        np.testing.assert_array_equal(x.solution, y.solution)
    check_messages(b)


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="Two simultaneous workers required")
@pytest.mark.parametrize(
    ("cls", "mode"), [(IslandEnsemble, "stateful"), (CooperativeEnsemble, "restart")]
)
@pytest.mark.parametrize("backend", ["thread", "process"])
def test_slow_first_or_second_island_has_identical_effects(problem, cls, mode, backend):
    model = ordered(cls, mode, sharing="archive", archive_size=15)
    baseline = model.solve(problem)
    verify(baseline, problem, 409)
    assert baseline.nfe == 409 and baseline.migration_history
    assert baseline.metadata["asynchronous"]["order"] == "deterministic"
    model.set_params(parallel_backend=backend)
    for slow in (True, False):
        objective = InvertedLatency(baseline.history.global_best[0]["solution"], slow)
        run = model.solve(dict(problem, obj_func=objective))
        assert objective.release.is_set() and objective.calls.value == run.nfe == 409
        assert_same(baseline, run)


@pytest.mark.parametrize("cls", [CooperativeEnsemble, IslandEnsemble])
@pytest.mark.parametrize("mode", ["stateful", "restart"])
@pytest.mark.parametrize("sharing", ["archive", "global_best", "population"])
def test_local_triggers_and_quotas_reproduce(problem, cls, mode, sharing):
    problem["minmax"] = "max"
    model = ordered(cls, mode, sharing=sharing, diversity_threshold=100, stagnation=2)
    first = model.solve(problem)
    verify(first, problem, 409)
    assert first.migration_history
    assert all(e["trigger"] in ("stagnation", "diversity") for e in first.migration_history)
    assert [e["nfe"] for e in first.history.global_best] == list(range(1, 410))
    assert first.metadata["asynchronous"]["schedule"] == [
        a["source"] for a in first.allocation_history if a["kind"] != "migration"
    ]
    problem["obj_func"].calls.clear()
    repeat = model.solve(problem)
    verify(repeat, problem, 409)
    assert_same(first, repeat)


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="Two workers required")
def test_unequal_costs_advance_without_round_barriers(problem):
    model = IslandEnsemble(
        {"small": PSO.OriginalPSO(20, 10), "large": DE.OriginalDE(20, 38)},
        max_evaluations=205,
        n_jobs=2,
        migration_mode="async",
        async_order="deterministic",
        migration_interval=1,
        seed=17,
        replacement="worst",
    )
    result = model.solve(problem)
    verify(result, problem, 205)
    stats = result.metadata["asynchronous"]
    assert stats["schedule"][:4] == ["small", "small", "small", "large"]
    assert stats["superseded"] >= 1
    assert result.migration_history[0]["destination_cycle"] == 0
    assert result.migration_history[0]["source_cycle"] == 2
    problem["obj_func"].calls.clear()
    light = model.set_params(save_history=False).solve(problem)
    assert "schedule" not in light.metadata["asynchronous"]
    assert not light.migration_history
    assert result.optimizer_contributions == light.optimizer_contributions
    assert result.fitness == light.fitness


@pytest.mark.parametrize("budget", [1, 5, 19, 22, 23, 68, 71])
def test_partial_intervals_flush_measured_trials(problem, models, budget):
    model = IslandEnsemble(
        models,
        seed=2,
        max_evaluations=budget,
        n_jobs=2,
        migration_mode="async",
        async_order="deterministic",
        migration_interval=1,
        reevaluate=True,
    )
    a = model.solve(problem)
    verify(a, problem, budget)
    assert len(a.history.global_best) == a.nfe == budget
    problem["obj_func"].calls.clear()
    assert_same(a, model.solve(problem))


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (dict(seed=None), "seed"),
        (dict(max_time=1), "max_time"),
        (dict(migration_mode="sync"), "asynchronous"),
        (dict(async_order="invalid"), "async_order"),
    ],
)
def test_order_validation_before_calls(problem, models, options, error):
    args = dict(seed=4, migration_mode="async", async_order="deterministic")
    with pytest.raises(ValueError, match=error):
        CooperativeEnsemble(models, **(args | options)).solve(problem)
    assert not problem["obj_func"].calls


def test_failed_measurement_keeps_its_logical_slot(problem):
    model = ordered(CooperativeEnsemble, "stateful", error_policy="skip")
    baseline = model.solve(problem)
    bad = baseline.history.global_best[0]["solution"]
    attempts = []

    def fail_once(x):
        attempts.append(x.copy())
        if np.array_equal(x, bad):
            raise ValueError("rejected by simulator")
        return sphere(x)

    result = model.solve(dict(problem, obj_func=fail_once))
    assert result.nfe == len(attempts) == 1 + 137 + 169
    assert result.history.global_best[0]["nfe"] == 2
    assert result.history.global_best[-1]["nfe"] == result.nfe
    assert result.allocation_history[0]["stop"] == "error"
    assert set(result.metadata["errors"]) == {"a"}
    assert_same(result, model.solve(dict(problem, obj_func=fail_once)))


@pytest.mark.parametrize("pause_after", [2, 27, 53])
def test_paused_interval_publishes_the_measured_prefix(problem, models, tmp_path, pause_after):
    model = IslandEnsemble(
        models,
        seed=2,
        max_evaluations=103,
        migration_mode="async",
        async_order="deterministic",
        migration_interval=1,
        reevaluate=True,
    )
    opts = dict(checkpoint_path=tmp_path / "ordered.json", objective_id="sphere")
    paused = model.solve(problem, pause_after=pause_after, **opts)
    verify(paused, problem, pause_after)
    assert paused.nfe == len(paused.convergence) == pause_after
    assert paused.termination_reason == "checkpoint"
    result = model.resume(problem, **opts)
    verify(result, problem, 103)
    assert_same(result, model.solve(dict(problem, obj_func=sphere)))
