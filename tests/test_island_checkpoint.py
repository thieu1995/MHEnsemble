"""Pause concurrent searches at exact call counts and independently audit replay."""

import multiprocessing as mp
from collections import Counter

import numpy as np
import pytest
from test_async_reproducibility import assert_same, ordered, sphere

from mhensemble import CooperativeEnsemble, IslandEnsemble


class Measurements:
    """A process-safe independent trace, including migrant re-evaluations."""

    def __init__(self, n=409):
        ctx = mp.get_context("spawn")
        self.n = ctx.Value("i", 0)
        self.rows = ctx.Array("d", 4 * n)

    def __call__(self, x):
        with self.n.get_lock():
            i = self.n.value
            self.n.value += 1
        self.rows[4 * i : 4 * i + 4] = x
        return sphere(x)

    @property
    def points(self):
        return np.array(self.rows[: 4 * self.n.value]).reshape(-1, 4)


@pytest.mark.parametrize("backend", ["thread", "process"])
@pytest.mark.parametrize(
    ("cls", "mode"), [(IslandEnsemble, "stateful"), (CooperativeEnsemble, "restart")]
)
def test_concurrent_checkpoint_recovery(problem, tmp_path, backend, cls, mode):
    model = ordered(cls, mode, sharing="archive", archive_size=14)
    expected = Measurements()
    direct = model.solve(dict(problem, obj_func=expected))
    objective = Measurements()
    problem["obj_func"] = objective
    opts = dict(checkpoint_path=tmp_path / "islands.json", objective_id="sphere")
    model.set_params(parallel_backend=backend)
    for old, stop in [(0, 7), (7, 123), (123, None)]:
        result = (model.solve if old == 0 else model.resume)(
            problem, **opts, pause_after=stop, checkpoint_interval=20
        )
        assert result.nfe == objective.n.value == (stop or 409)
        assert len(result.convergence) == result.nfe == sum(result.optimizer_evaluations.values())
        assert result.metadata["checkpoint"]["restored_evaluations"] == old
        assert result.metadata["checkpoint"]["new_evaluations"] == result.nfe - old
        assert result.fitness == min(sphere(x) for x in objective.points)
        if stop:
            assert result.termination_reason == "checkpoint"
    assert Counter(map(tuple, objective.points)) == Counter(map(tuple, expected.points))
    assert_same(direct, result)


@pytest.mark.parametrize("mode", ["stateful", "restart"])
def test_resume_with_replayed_schedule_many_stops(problem, tmp_path, mode):
    model = ordered(CooperativeEnsemble, mode)
    direct = model.solve(dict(problem, obj_func=sphere))
    model.set_params(
        async_order="replay", async_schedule=direct.metadata["asynchronous"]["schedule"]
    )
    options = dict(checkpoint_path=tmp_path / "multi.json", objective_id="sphere")
    for i, stop in enumerate([1, 23, 41, 69, 112, 213, 323, 408, None]):
        result = (model.resume if i else model.solve)(problem, **options, pause_after=stop)
        assert result.nfe == len(problem["obj_func"].calls) == (stop or 409)
    assert_same(direct, result)


@pytest.mark.parametrize("backend", ["thread", "process"])
def test_all_island_prefixes_are_verified_before_live_work(problem, tmp_path, backend):
    model = ordered(IslandEnsemble, "stateful", parallel_backend=backend)
    objective = Measurements()
    problem["obj_func"] = objective
    options = dict(checkpoint_path=tmp_path / "valid.json", objective_id="sphere")
    model.solve(problem, pause_after=103, **options)
    contents = options["checkpoint_path"].read_bytes()
    # Change the last measured row alone. Earlier streams must not start
    # invoking the objective while this worker is still being validated.
    altered = dict(problem, repair=ChangedRepair(objective.points[-1]))
    with pytest.raises(ValueError, match="diverged"):
        model.resume(altered, **options)
    assert objective.n.value == 103
    assert options["checkpoint_path"].read_bytes() == contents
    with pytest.raises(ValueError, match="configuration"):
        model.set_params(seed=27).resume(problem, **options)
    assert objective.n.value == 103


class ChangedRepair:
    def __init__(self, target):
        self.target = target

    def __call__(self, x):
        return x * 0.5 if np.array_equal(x, self.target) else x


@pytest.mark.parametrize("order", ["arrival", "record"])
def test_unrepeatable_concurrent_order_rejected(order, problem, tmp_path):
    model = ordered(IslandEnsemble, "stateful").set_params(async_order=order)
    with pytest.raises(ValueError, match="deterministic"):
        model.solve(
            problem, checkpoint_path=tmp_path / "recovery.json", objective_id="test", pause_after=50
        )
    assert not problem["obj_func"].calls


def test_periodic_recovery_repeats_only_unsaved_measurements(problem, tmp_path):
    import json

    model = ordered(IslandEnsemble, "stateful")
    options = dict(checkpoint_path=tmp_path / "periodic.json", objective_id="sphere")
    baseline = model.solve(dict(problem, obj_func=sphere))
    counter = problem["obj_func"]

    def interrupted(x):
        if len(counter.calls) >= 84:
            raise InterruptedError("simulator stopped")
        return counter(x)

    with pytest.raises(InterruptedError, match="simulator"):
        model.solve(dict(problem, obj_func=interrupted), checkpoint_interval=25, **options)
    data = json.loads(options["checkpoint_path"].read_bytes())["data"]
    saved = len(data["measurements"])
    assert data["status"] == "paused" and 75 <= saved < len(counter.calls)
    old = len(counter.calls)
    result = model.resume(problem, **options)
    assert result.nfe == saved + len(counter.calls) - old
    assert_same(baseline, result)
