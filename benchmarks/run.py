"""Run matched-budget experiments with a JSON configuration."""

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import mealpy as m
import numpy as np
from scipy.stats import rankdata

import mhensemble as mh
from mhensemble.adapters import STATEFUL_BY_NAME
from mhensemble.analysis import compare_paired
from mhensemble.core.budget import integer
from mhensemble.core.result import serializable

from .problems import problem

OPTIMIZERS = {
    "PSO": m.PSO.OriginalPSO,
    "DE": m.DE.OriginalDE,
    "GWO": m.GWO.OriginalGWO,
    "WOA": m.WOA.OriginalWOA,
    "GA": m.GA.OriginalGA,
    "JADE": m.DE.JADE,
    "SHADE": m.SHADE.OriginalSHADE,
}
ENSEMBLES = {
    "multi_start": mh.IndependentEnsemble,
    "independent": mh.IndependentEnsemble,
    "weighted": mh.WeightedEnsemble,
    "sequential": mh.SequentialEnsemble,
    "stacking": mh.StackingEnsemble,
    "cooperative": mh.CooperativeEnsemble,
    "island": mh.IslandEnsemble,
    "adaptive": mh.AdaptiveEnsemble,
    "bandit": mh.BanditEnsemble,
}


def build_method(name, config, seed):
    """Wrap single baselines in the same evaluation ledger as ensembles."""
    budget = config["budget"]

    def create(key):
        cls = OPTIMIZERS.get(key) or STATEFUL_BY_NAME.get(key)
        if cls is None:
            raise ValueError(
                f"Unknown benchmark optimizer {key!r}. Use a baseline or a registered Module.Class name"
            )
        params = {"epoch": min(budget, 100000), "pop_size": config["population"]}
        params.update(config.get("optimizers", {}).get(key, {}))
        return cls(**params)

    common = dict(max_evaluations=budget, seed=seed)
    if name in OPTIMIZERS or name in STATEFUL_BY_NAME:
        return mh.IndependentEnsemble([create(name)], **common)
    if name not in ENSEMBLES:
        raise ValueError(f"Unknown benchmark method {name!r}")
    portfolio = config.get("portfolio", list(OPTIMIZERS))
    if not portfolio:
        raise ValueError("A benchmark portfolio must contain at least one optimizer")
    size = integer(config["ensemble_size"], "ensemble_size")
    models = [
        create(portfolio[0 if name == "multi_start" else i % len(portfolio)]) for i in range(size)
    ]
    options = dict(config.get("strategies", {}).get(name, {}))
    if name == "stacking":
        options["final_optimizer"] = create(options.pop("final_optimizer", "DE"))
    if name in ("island", "cooperative"):
        options.setdefault("migration_interval", 2)
    if name == "weighted":
        options.setdefault("weighting", "rank")
    return ENSEMBLES[name](models, **options, **common)


def trial(task):
    """Run one method on a fresh objective and store call-indexed observations."""
    config, function, d, method, seed = task
    p = problem(function, d)
    result = build_method(method, config, seed).solve(p)
    if result.nfe != config["budget"]:
        raise ValueError(
            f"{method} used {result.nfe} calls. Increase epoch limits to match budgets"
        )
    target = config.get("targets", {}).get(function)
    stride = integer(config.get("stride", 1), "stride")
    curve = result.convergence
    ids = list(range(1, len(curve) + 1, stride))
    if ids[-1] != result.nfe:
        ids.append(result.nfe)
    return dict(
        function=function,
        dimension=len(result.solution),
        method=method,
        seed=seed,
        fitness=result.fitness,
        nfe=result.nfe,
        runtime=result.runtime,
        success=None if target is None else result.fitness <= target,
        solution=result.solution,
        convergence=[[i, curve[i - 1]] for i in ids],
        contributions=result.optimizer_contributions,
        evaluations=result.optimizer_evaluations,
        metadata=result.metadata,
    )


def summarize(rows, methods):
    """Compute within-problem summaries and across-problem mean ranks."""
    groups = sorted({(r["function"], r["dimension"]) for r in rows})
    summary = []
    ranks = []
    paired = {k: [] for k in methods}
    for key in groups:
        block = []
        for method in methods:
            runs = [
                r for r in rows if (r["function"], r["dimension"]) == key and r["method"] == method
            ]
            scores = np.array([r["fitness"] for r in runs])
            median = float(np.median(scores))
            paired[method].append(median)
            block.append(
                dict(
                    function=key[0],
                    dimension=key[1],
                    method=method,
                    runs=len(runs),
                    best=scores.min(),
                    mean=scores.mean(),
                    std=scores.std(ddof=1) if len(runs) > 1 else None,
                    median=median,
                    nfe=runs[0]["nfe"],
                    mean_seconds=np.mean([r["runtime"] for r in runs]),
                    success_rate=None
                    if runs[0]["success"] is None
                    else np.mean([r["success"] for r in runs]),
                )
            )
        rank = rankdata([r["median"] for r in block])
        ranks.append(rank)
        for r, value in zip(block, rank, strict=True):
            r["rank"] = value
        summary.extend(block)
    ranking = [
        dict(method=k, mean_rank=v) for k, v in zip(methods, np.mean(ranks, axis=0), strict=True)
    ]
    return summary, sorted(ranking, key=lambda r: r["mean_rank"]), paired


def export(out: Path, name: str, rows: list[dict]):
    """Write the same records in JSON and CSV with nested values encoded as JSON."""
    records = serializable(rows)
    (out / f"{name}.json").write_text(json.dumps(records, allow_nan=False), encoding="utf8")
    with (out / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
            )


def run(config: dict) -> list:
    """Execute matched trials and fail explicitly on unequal realized budgets."""
    workers = min(integer(config["workers"], "workers"), os.cpu_count() or 1)
    seeds = config.get("seeds")
    if seeds is None:
        seeds = (
            np.random.SeedSequence(config["seed"])
            .generate_state(integer(config["runs"], "runs"))
            .tolist()
        )
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct seeds")
    methods = config.get("methods", list(OPTIMIZERS) + list(ENSEMBLES))
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Use distinct methods")
    jobs = [
        (config, f, d, k, s)
        for f in config["functions"]
        for d, k, s in product([4] if f == "gear_ratio" else config["dimensions"], methods, seeds)
    ]
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(trial, jobs))
    summary, ranking, paired = summarize(rows, methods)
    for name, records in [("raw", rows), ("summary", summary), ("ranking", ranking)]:
        export(out, name, records)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    if config.get("reference"):
        stats = compare_paired(paired, config["reference"])
        (out / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("smoke.json"))
    options = parser.parse_args()
    config = json.loads(options.config.read_text(encoding="utf8"))
    records = run(config)
    print(len(records), "runs,", sum(r["nfe"] for r in records), "calls in", config["output"])
