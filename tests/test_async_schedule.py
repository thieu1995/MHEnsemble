"""Record live worker boundaries and replay their effects under different latency."""

import json
import os

import pytest
from conftest import verify
from test_async_migration import GatedObjective
from test_async_reproducibility import assert_same, ordered, sphere

from mhensemble import CooperativeEnsemble, IslandEnsemble


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="Concurrent islands required")
@pytest.mark.parametrize("mode", ["stateful", "restart"])
@pytest.mark.parametrize("backend", ["thread", "process"])
def test_record_fast_sender_and_replay_without_gate(problem, models, mode, backend):
    objective = GatedObjective()
    sent = []

    def select(ranked, size, rng):
        sent.append(ranked[0].source)
        if len(sent) == 3:
            objective.release.set()
        return ranked[:size]

    model = IslandEnsemble(
        models,
        max_evaluations=320,
        island_budgets=[160, 160],
        execution_mode=mode,
        n_jobs=2,
        seed=13,
        migration_interval=1,
        migration_size=2,
        migration_mode="asynchronous",
        async_order="record",
        selection=select,
        replacement="worst",
        reevaluate=True,
        parallel_backend=backend,
    )
    run = model.solve(dict(problem, obj_func=objective))
    stats = run.metadata["asynchronous"]
    assert stats["order"] == "record" and stats["superseded"] >= 2
    schedule = json.loads(run.to_json())["metadata"]["asynchronous"]["schedule"]
    assert run.nfe == objective.entered.value == 320
    assert len(set(schedule[:3])) == 1 and sent[:3] == schedule[:3]
    replay = model.set_params(
        async_order="replay", async_schedule=schedule, selection="top_k", parallel_backend="thread"
    )
    repeat = replay.solve(problem)
    verify(repeat, problem, 320)
    assert repeat.metadata["asynchronous"]["order"] == "replay"
    assert_same(run, repeat)
    assert schedule == stats["schedule"]


@pytest.mark.parametrize("sharing", ["global_best", "archive", "population"])
@pytest.mark.parametrize("mode", ["stateful", "restart"])
def test_replay_with_multiple_islands_per_worker(problem, sharing, mode):
    model = ordered(CooperativeEnsemble, mode, sharing=sharing, stagnation=2)
    run = model.set_params(async_order="record").solve(problem)
    verify(run, problem, 409)
    schedule = tuple(run.metadata["asynchronous"]["schedule"])
    model.set_params(async_order="replay", async_schedule=schedule)
    problem["obj_func"].calls.clear()
    replay = model.solve(problem)
    verify(replay, problem, 409)
    assert_same(run, replay)
    light = model.set_params(save_history=False).solve(dict(problem, obj_func=sphere))
    assert "schedule" not in light.metadata["asynchronous"]
    assert not light.migration_history
    assert light.fitness == run.fitness
    assert light.optimizer_contributions == run.optimizer_contributions


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        (dict(async_order="record", save_history=False), "save_history"),
        (dict(async_order="record", async_schedule=["a"]), "requires"),
        (dict(async_order="replay"), "nonempty"),
        (dict(async_order="replay", async_schedule=[]), "nonempty"),
        (dict(async_order="replay", async_schedule="a"), "nonempty"),
        (dict(async_order="replay", async_schedule=[4]), "nonempty"),
        (dict(async_order="replay", async_schedule=["x"]), "Unknown"),
    ],
)
def test_reject_invalid_schedule_before_calls(problem, settings, error):
    model = ordered(IslandEnsemble, "stateful")
    with pytest.raises(ValueError, match=error):
        model.set_params(**settings).solve(problem)
    assert not problem["obj_func"].calls


def test_replay_requires_exact_dispatched_intervals(problem):
    model = ordered(IslandEnsemble, "stateful")
    schedule = model.solve(problem).metadata["asynchronous"]["schedule"]
    replay = model.set_params(async_order="replay", async_schedule=schedule)
    assert replay.solve(problem).metadata["asynchronous"]["schedule"] == schedule
    for invalid, error in [
        (schedule[:-1], "ended before"),
        (schedule + ["a"], "extra"),
        (["c", *schedule], "no dispatched interval"),
    ]:
        problem["obj_func"].calls.clear()
        with pytest.raises(ValueError, match=error):
            replay.set_params(async_schedule=invalid).solve(problem)
        assert len(problem["obj_func"].calls) <= 409
