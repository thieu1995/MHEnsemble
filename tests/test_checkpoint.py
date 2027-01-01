"""Verify portable checkpoints against the full unbroken objective trace."""

import json
import multiprocessing as mp

import numpy as np
import pytest
from conftest import Counter, verify
from mealpy import PSO, FloatVar

import mhensemble as mh


class Selector:
    def predict(self, X):
        return X[:, 0]


def make_model(cls, models, mode):
    params = dict(execution_mode=mode, seed=17, max_evaluations=161)
    if cls is mh.StackingEnsemble:
        return cls(models, models[0], stacking_strategy="blocks", random_blocks=True, **params)
    if cls is mh.LearnedEnsemble:
        return cls(models, estimator=Selector(), **params)
    if cls in (mh.CooperativeEnsemble, mh.IslandEnsemble):
        return cls(
            models,
            migration_interval=1,
            migration_mode="async" if cls is mh.IslandEnsemble else "sync",
            reevaluate=True,
            replacement="worst",
            **params,
        )
    return cls(models, **params)


@pytest.mark.parametrize(
    ("cls", "mode"),
    [
        (cls, mode)
        for cls in (
            mh.IndependentEnsemble,
            mh.WeightedEnsemble,
            mh.SequentialEnsemble,
            mh.StackingEnsemble,
            mh.CooperativeEnsemble,
            mh.IslandEnsemble,
            mh.AdaptiveEnsemble,
            mh.BanditEnsemble,
            mh.LearnedEnsemble,
        )
        for mode in cls.modes
    ],
)
def test_resume_twice_across_search_boundaries(problem, models, tmp_path, cls, mode):
    reference = Counter()
    direct = make_model(cls, models, mode).solve(dict(problem, obj_func=reference))
    path = tmp_path / "experiment" / "run.json"
    options = dict(checkpoint_path=path, objective_id="sphere-v1")
    first = make_model(cls, models, mode).solve(problem, pause_after=27, **options)
    verify(first, problem, 27)
    assert first.termination_reason == "checkpoint" and first.nfe == 27
    second = make_model(cls, models, mode).resume(problem, pause_after=121, **options)
    verify(second, problem, 121)
    assert second.termination_reason == "checkpoint" and second.nfe == 121
    result = make_model(cls, models, mode).resume(problem, **options)
    verify(result, problem, 161)
    assert result.metadata["checkpoint"] == dict(
        status="finished",
        objective_id="sphere-v1",
        restored_evaluations=121,
        new_evaluations=result.nfe - 121,
    )
    assert result.nfe == direct.nfe
    assert result.optimizer_evaluations == direct.optimizer_evaluations
    assert result.optimizer_contributions == direct.optimizer_contributions
    assert result.allocation_history == direct.allocation_history
    assert result.migration_history == direct.migration_history
    assert result.metadata["seeds"] == direct.metadata["seeds"]
    np.testing.assert_array_equal(result.convergence, direct.convergence)
    np.testing.assert_array_equal(
        [x for x, _ in problem["obj_func"].calls], [x for x, _ in reference.calls]
    )
    with pytest.raises(ValueError, match="paused"):
        make_model(cls, models, mode).resume(problem, **options)


def test_recovery_during_initialization_with_no_seed_or_history(problem, models, tmp_path):
    options = dict(checkpoint_path=tmp_path / "pause.json", objective_id="negative-sphere")
    problem.update(minmax="max", obj_func=Counter(lambda x: -x @ x))
    model = mh.IslandEnsemble(models, save_history=False, max_evaluations=100)
    paused = model.solve(problem, pause_after=2, **options)
    resumed = model.resume(problem, **options)
    assert paused.nfe == 2 and resumed.nfe == len(problem["obj_func"].calls) == 100
    assert resumed.metadata["entropy"] == paused.metadata["entropy"]
    assert not resumed.history.global_best
    reference = Counter(lambda x: -x @ x)
    model.set_params(seed=paused.metadata["entropy"]).solve(dict(problem, obj_func=reference))
    np.testing.assert_array_equal(
        [x for x, _ in problem["obj_func"].calls], [x for x, _ in reference.calls]
    )


def test_recover_last_periodic_snapshot_after_failure(problem, models, tmp_path):
    path = tmp_path / "experiment.json"
    model = mh.IndependentEnsemble(models, max_evaluations=48, seed=4)
    calls = problem["obj_func"]
    failed = []

    def interrupted(x):
        if len(calls.calls) == 15:
            failed.append(x)
            raise InterruptedError("external stop")
        return calls(x)

    with pytest.raises(InterruptedError, match="external"):
        model.solve(
            dict(problem, obj_func=interrupted),
            checkpoint_path=path,
            objective_id="sphere",
            checkpoint_interval=5,
        )
    resumed = model.resume(problem, path, objective_id="sphere")
    verify(resumed, problem, 48)
    assert resumed.metadata["checkpoint"]["restored_evaluations"] == 15
    np.testing.assert_equal(calls.calls[15][0], failed[0])


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (dict(n_jobs=2), "n_jobs"),
        (dict(parallel_backend="process"), "backend"),
        (dict(max_time=10), "max_time"),
        (dict(error_policy="skip"), "error_policy"),
    ],
)
def test_unsafe_replay_rejected_before_search(problem, models, tmp_path, options, error):
    model = mh.IslandEnsemble(models, **options)
    with pytest.raises(ValueError, match=error):
        model.solve(problem, checkpoint_path=tmp_path / "run", objective_id="v1", pause_after=1)
    assert not problem["obj_func"].calls


def test_validate_identity_and_divergence_before_new_measurements(problem, models, tmp_path):
    path = tmp_path / "journal.json"
    model = mh.CooperativeEnsemble(models, seed=5, max_evaluations=200)
    with pytest.raises(ValueError, match="checkpoint_path"):
        model.solve(problem, pause_after=10)
    with pytest.raises(ValueError, match="objective_id"):
        model.solve(problem, checkpoint_path=path, pause_after=10)
    opts = dict(checkpoint_path=path, objective_id="sphere")
    with pytest.raises(ValueError, match="pause_after"):
        model.solve(problem, pause_after=200, **opts)
    model.solve(problem, pause_after=13, **opts)
    content = path.read_bytes()
    with pytest.raises(FileExistsError):
        model.solve(problem, **opts)
    with pytest.raises(ValueError, match="objective_id"):
        model.resume(problem, path, objective_id="different")
    with pytest.raises(ValueError, match="pause_after"):
        model.resume(problem, pause_after=13, **opts)
    with pytest.raises(ValueError, match="configuration"):
        model.set_params(max_evaluations=300).resume(problem, **opts)
    model.set_params(max_evaluations=200)
    with pytest.raises(ValueError, match="bounds"):
        model.resume(dict(problem, bounds=FloatVar((-6.0,) * 4, (6.0,) * 4)), **opts)
    with pytest.raises(ValueError, match="diverged at call 1"):
        model.resume(dict(problem, repair=lambda x: x * 0.9), **opts)
    pending = json.loads(content)["data"]["pending"][1]

    def change_next(x):
        return x * 0.9 if np.array_equal(x, pending) else x

    with pytest.raises(ValueError, match="first unmeasured"):
        model.resume(dict(problem, repair=change_next), **opts)
    assert path.read_bytes() == content
    data = json.loads(content)
    data["data"]["measurements"][0][1] = 3.0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="integrity"):
        model.resume(problem, **opts)
    path.write_text("{")
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        model.resume(problem, **opts)
    assert len(problem["obj_func"].calls) == 13


def _write_from_child(path):
    problem = dict(
        bounds=FloatVar((-5.0,) * 4, (5.0,) * 4), minmax="min", obj_func=Counter(), log_to=None
    )
    result = mh.IndependentEnsemble([PSO.OriginalPSO(10, 10)], seed=17, max_evaluations=52).solve(
        problem, checkpoint_path=path, objective_id="sphere", pause_after=17
    )
    assert result.nfe == len(problem["obj_func"].calls) == 17


def test_resume_in_another_interpreter(tmp_path, problem):
    path = tmp_path / "worker.json"
    process = mp.get_context("spawn").Process(target=_write_from_child, args=(path,))
    process.start()
    process.join(60)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("Checkpoint producer timed out")
    assert process.exitcode == 0
    model = mh.IndependentEnsemble([PSO.OriginalPSO(10, 10)], seed=17, max_evaluations=52)
    resumed = model.resume(problem, path, objective_id="sphere")
    assert len(problem["obj_func"].calls) == resumed.nfe - 17 == 35
    direct = model.solve(dict(problem, obj_func=lambda x: x @ x))
    np.testing.assert_equal(resumed.convergence, direct.convergence)
