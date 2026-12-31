"""Deterministic functions and lazy adapters for selected benchmark suites."""

import numpy as np
from mealpy import FloatVar


def sphere(x):
    return x @ x


def rosenbrock(x):
    return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)


def rastrigin(x):
    return np.sum(x * x - 10 * np.cos(2 * np.pi * x) + 10)


def griewank(x):
    return 1 + x @ x / 4000 - np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1))))


def ackley(x):
    return (
        -20 * np.exp(-0.2 * np.sqrt(np.mean(x**2)))
        - np.exp(np.mean(np.cos(2 * np.pi * x)))
        + 20
        + np.e
    )


FUNCTIONS = {
    "sphere": (sphere, 5.12),
    "rosenbrock": (rosenbrock, 5.0),
    "rastrigin": (rastrigin, 5.12),
    "griewank": (griewank, 600.0),
    "ackley": (ackley, 32.0),
}


def problem(name: str, dimension: int) -> dict:
    """Construct a fresh instance per run so external counters stay local."""
    if dimension < 2:
        raise ValueError("Use at least two dimensions")
    if name in FUNCTIONS:
        fn, width = FUNCTIONS[name]
        lb, ub = (-width,) * dimension, (width,) * dimension
    elif name == "gear_ratio":
        from enoppy.paper_based.design_2020 import GearRatioProblem

        design = GearRatioProblem()
        lb, ub = design.lb, design.ub

        def fn(x):
            return design.evaluate(np.rint(x))
    else:
        from opfunu.cec_based import F12014, F12017
        from opfunu.name_based import Ackley01, Sphere

        suites = {
            "cec2014_f1": F12014,
            "cec2017_f1": F12017,
            "opfunu_sphere": Sphere,
            "opfunu_ackley": Ackley01,
        }
        if name not in suites:
            raise ValueError(f"Unknown benchmark {name!r}")
        if name.startswith("cec") and dimension not in (10, 30, 50, 100):
            raise ValueError("Use CEC dimension 10, 30, 50 or 100")
        instance = suites[name](ndim=dimension)
        fn = instance.evaluate
        lb, ub = instance.lb, instance.ub
    return dict(bounds=FloatVar(lb=lb, ub=ub), name=name, obj_func=fn, minmax="min", log_to=None)
