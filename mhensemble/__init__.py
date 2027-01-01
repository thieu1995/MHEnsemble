"""Ensemble, cooperative and hybrid single-objective optimization."""

from ._version import __version__
from .core import (
    Candidate,
    EliteArchive,
    EnsembleHistory,
    EnsembleResult,
    EvaluationBudget,
    ObjectiveEvaluator,
)
from .core.base import BaseEnsemble
from .ensemble import (
    AdaptiveEnsemble,
    BanditEnsemble,
    CooperativeEnsemble,
    IndependentEnsemble,
    IslandEnsemble,
    LearnedEnsemble,
    SequentialEnsemble,
    StackingEnsemble,
    WeightedEnsemble,
)

__all__ = [
    "__version__",
    "BaseEnsemble",
    "Candidate",
    "EliteArchive",
    "EnsembleHistory",
    "EnsembleResult",
    "EvaluationBudget",
    "ObjectiveEvaluator",
    "IndependentEnsemble",
    "SequentialEnsemble",
    "StackingEnsemble",
    "WeightedEnsemble",
    "CooperativeEnsemble",
    "IslandEnsemble",
    "AdaptiveEnsemble",
    "BanditEnsemble",
    "LearnedEnsemble",
]
