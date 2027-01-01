"""Check the worked example using the package's public API and saved records."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("budget", [3, 241, 480])
def test_curve_fitting_records(tmp_path, budget):
    example = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "68_curve_fitting.py"))
    scores = example["compare"](tmp_path, budget=budget, seed=19)
    time, values = example["observations"]()
    test = np.arange(len(time)) % 4 == 0
    assert set(scores) == {"independent", "cooperative"}
    for method, row in scores.items():
        record = json.loads((tmp_path / f"{method}-19.json").read_text())
        residual = example["predict"](np.array(record["solution"]), time) - values
        assert record["nfe"] == row["nfe"] == budget
        assert list(record["optimizer_evaluations"].values()) == [(budget + 1) // 2, budget // 2]
        assert row["test_rmse"] == pytest.approx(np.sqrt(np.mean(residual[test] ** 2)))
        assert record["fitness"] == pytest.approx(np.mean(residual[~test] ** 2))
        assert row["train_rmse"] == pytest.approx(np.sqrt(record["fitness"]))
    assert scores["independent"]["migrations"] == 0
    if budget >= 241:
        assert scores["cooperative"]["migrations"] > 0


def test_catalog_links_to_every_script():
    examples = Path(__file__).parents[1] / "examples"
    catalog = (examples / "README.md").read_text(encoding="utf-8")
    missing = [p.name for p in examples.glob("*.py") if f"]({p.name})" not in catalog]
    assert not missing, f"Add these scripts to the example catalog: {missing}"
