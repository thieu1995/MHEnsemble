"""Check held-out learning, separate training costs and paired deployments."""

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.run import run


@pytest.fixture
def config(tmp_path):
    path = Path(__file__).parents[1] / "benchmarks" / "strategies.json"
    cfg = json.loads(path.read_text())
    cfg.update(output=str(tmp_path), seeds=[99], functions=["sphere"])
    cfg["training"].update(seeds=[31], trees=5)
    return cfg


def test_all_nine_and_offline_accounting(config, tmp_path):
    pytest.importorskip("sklearn")
    rows = run(config)
    assert len(rows) == 9
    assert len({r["metadata"]["ensemble"] for r in rows}) == 9
    assert all(r["nfe"] == 240 for r in rows)
    training = json.loads((tmp_path / "training.json").read_text())
    (report,) = json.loads((tmp_path / "training_summary.json").read_text())
    assert len(training) == 3
    assert {r["function"] for r in training} == set(config["training"]["functions"])
    assert sum(r["nfe"] for r in training) == report["training_nfe"] == 720
    assert sum(r["rows"] for r in training) == report["rows"] > 0
    assert report["fit_seconds"] >= 0
    assert len((tmp_path / "training.csv").read_text().splitlines()) == 4
    assert (tmp_path / "training_summary.csv").is_file()
    result = next(r for r in rows if r["method"] == "learned")
    decisions = result["metadata"]["selector_decisions"]
    assert decisions and decisions[0]["nfe"] - decisions[0]["used"] == 72
    for item in decisions:
        assert item["source"] == item["eligible"][np.argmax(item["predictions"])]
    config.update(methods=["learned"], workers=1)
    (repeated,) = run(config)
    assert repeated["convergence"] == result["convergence"]
    np.testing.assert_array_equal(repeated["solution"], result["solution"])


@pytest.mark.parametrize("family", ["sphere", "opfunu_sphere"])
def test_reject_overlap_before_training(config, family, tmp_path):
    config["training"]["functions"] = [family]
    with pytest.raises(ValueError, match="overlap"):
        run(config)
    assert not (tmp_path / "training.json").exists()


def test_requires_training(config):
    del config["training"]
    with pytest.raises(ValueError, match="training"):
        run(config)


def test_reject_empty_prediction_trace(config):
    pytest.importorskip("sklearn")
    config.update(methods=["learned"], budget=50)
    with pytest.raises(ValueError, match="deployment budget"):
        run(config)


def test_default_protocol_stays_lightweight(tmp_path, config):
    del config["methods"], config["training"]
    rows = run(config)
    assert len(rows) == 16 and all(r["method"] != "learned" for r in rows)
    assert not (tmp_path / "training.json").exists()
