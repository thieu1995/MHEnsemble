"""Exercise the published quick start and each follow-on example in isolation."""

import json
import re
import runpy
from pathlib import Path

import numpy as np
import pytest

from mhensemble import EnsembleResult

README = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"^```python\n(.*?)^```", README, re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize(
    ("block", "output"),
    [
        (0, "result"),
        (1, "baseline"),
        (2, "combined"),
        (3, "refined"),
        (4, "stacked"),
        (5, "distributed"),
        (6, "allocated"),
        (7, "selected"),
        (8, "prediction_run"),
        (9, "result"),
        (10, "resumed"),
    ],
)
def test_readme_examples(tmp_path, monkeypatch, block, output):
    if output == "prediction_run":
        pytest.importorskip("sklearn")
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "example.py"
    script.write_text(BLOCKS[0] + ("\n" + BLOCKS[block] if block else ""), encoding="utf-8")
    namespace = runpy.run_path(str(script))
    run = namespace[output]
    assert isinstance(run, EnsembleResult)
    assert 0 < run.nfe == sum(run.optimizer_evaluations.values()) <= 600
    assert run.fitness == pytest.approx(namespace["objective"](run.solution))
    if output == "baseline":
        assert run.optimizer_evaluations == {"swarm": 400, "de": 200}
    elif output == "prediction_run":
        assert namespace["training_calls"] == 3 * 600
    elif output == "distributed":
        assert run.migration_history
        assert 0 <= namespace["accepted"] <= len(run.migration_history)
        assert {event["source"] for event in run.migration_history} == set(
            run.optimizer_evaluations
        )
    elif output == "resumed":
        assert namespace["paused"].nfe == 200
        assert run.metadata["checkpoint"]["new_evaluations"] == 400
        np.testing.assert_array_equal(run.convergence, namespace["result"].convergence)
    elif block == 9:
        from matplotlib import pyplot as plt

        plt.close(namespace["figure"])
        assert json.loads(Path("run.json").read_text())["fitness"] == run.fitness
        table = Path("optimizers.csv").read_text()
        assert all(name in table for name in run.optimizer_evaluations)
        assert "<svg" in Path("convergence.svg").read_text()
