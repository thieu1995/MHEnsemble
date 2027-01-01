"""Exact, safe lookups for library configurations and matched-budget trials."""

import json
from pathlib import Path

import mealpy as m
import pytest
from conftest import registered_model

from benchmarks.run import build_method, run
from mhensemble.adapters import STATEFUL_BY_NAME, STATEFUL_CLASSES, MealpyStepAdapter


def test_qualified_names_are_unique_and_read_only():
    assert len(STATEFUL_BY_NAME) == len(STATEFUL_CLASSES)
    assert set(STATEFUL_BY_NAME.values()) == set(STATEFUL_CLASSES)
    with pytest.raises(TypeError):
        STATEFUL_BY_NAME["PSO.CL_PSO"] = m.DE.OriginalDE


@pytest.mark.parametrize("name,cls", STATEFUL_BY_NAME.items(), ids=STATEFUL_BY_NAME.keys())
def test_same_class_in_library_and_benchmark(name, cls):
    params = registered_model(cls).get_parameters()
    step = MealpyStepAdapter(dict(optimizer=name, params=params))
    method = build_method(name, dict(budget=80, population=12, optimizers={name: params}), 19)
    assert type(step.adapter.prototype) is type(method.optimizers[0]) is cls


@pytest.mark.parametrize("key", ["GWO.DS_GWO", "GWO.OriginalDE", "os.system", "PSO.CL_PSO()"])
def test_unknown_qualified_name_is_rejected(key):
    with pytest.raises(ValueError, match="Unknown"):
        MealpyStepAdapter(dict(optimizer=key))
    with pytest.raises(ValueError, match="Unknown"):
        build_method(key, dict(budget=80), 7)
    with pytest.raises(ValueError, match="Unknown"):
        build_method("island", dict(budget=80, population=12, ensemble_size=2, portfolio=[key]), 7)


def test_registry_protocol(tmp_path):
    config = json.loads((Path(__file__).parents[1] / "benchmarks" / "registry.json").read_text())
    config.update(output=str(tmp_path), seeds=[42], functions=["sphere"])
    rows = run(config)
    assert [r["method"] for r in rows] == config["methods"]
    assert all(r["nfe"] == config["budget"] for r in rows)
    assert (tmp_path / "raw.csv").is_file()
