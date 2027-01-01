"""Optimizer integration."""

from .base import MealpyAdapter, OptimizerAdapter
from .multitask import MealpyMultitaskStepAdapter
from .registry import MULTITASK_CLASSES, STATEFUL_BY_NAME, STATEFUL_CLASSES
from .step import Capabilities, MealpyStepAdapter, capabilities

__all__ = [
    "MealpyAdapter",
    "OptimizerAdapter",
    "Capabilities",
    "MealpyStepAdapter",
    "STATEFUL_CLASSES",
    "MULTITASK_CLASSES",
    "MealpyMultitaskStepAdapter",
    "STATEFUL_BY_NAME",
    "capabilities",
]
