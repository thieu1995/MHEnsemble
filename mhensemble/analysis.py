"""Evaluation-aligned summaries and optional matched statistical comparisons."""

from collections.abc import Mapping

import numpy as np

from .core.result import EnsembleResult


def incumbent_at(result: EnsembleResult, evaluations) -> np.ndarray:
    """Sample the right-continuous incumbent at valid completion counts."""
    indices = np.array([row["nfe"] for row in result.history.global_best])
    ids = np.asarray(evaluations)
    if (
        not indices.size
        or ids.dtype.kind not in "iu"
        or np.any(ids < indices[0])
        or np.any(ids > result.nfe)
    ):
        raise ValueError("Request only recorded positive evaluation counts")
    return result.convergence[np.searchsorted(indices, ids, side="right") - 1]


def contributions(result: EnsembleResult, metric: str = "improvements") -> dict:
    """Extract one descriptive contribution measure per optimizer."""
    return {k: row[metric] for k, row in result.optimizer_contributions.items()}


def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values in input order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Supply a finite vector of probabilities")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def compare_paired(samples: Mapping[str, list], reference: str) -> dict:
    """Compare matched independent problem blocks, with lower values preferred.

    Each vector contains one statistic per problem in exactly the same order.
    Positive matched rank-biserial correlation favors the reference method.
    """
    from scipy.stats import friedmanchisquare, rankdata, wilcoxon

    x = np.asarray(list(samples.values()), dtype=float)
    if reference not in samples or x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError("At least two methods and two complete finite paired blocks required")
    result = {}
    if len(samples) >= 3:
        if np.all(x == x[0]):
            stat, p = 0.0, 1.0
        else:
            stat, p = friedmanchisquare(*x)
        result["friedman"] = {"statistic": float(stat), "p": float(p)}
    pairs = {}
    for method, y in samples.items():
        if method == reference:
            continue
        diff = np.asarray(y, dtype=float) - np.asarray(samples[reference], dtype=float)
        d = diff[diff != 0]
        ranks = rankdata(np.abs(d))
        effect = float(np.sign(d) @ ranks / ranks.sum()) if len(d) else 0.0
        p = wilcoxon(diff).pvalue if len(d) else 1.0
        pairs[method] = dict(p=float(p), rank_biserial=effect)
    for row, p in zip(pairs.values(), holm([row["p"] for row in pairs.values()]), strict=True):
        row["holm_p"] = float(p)
    result["wilcoxon"] = pairs
    return result
