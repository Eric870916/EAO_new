"""Named external optimizers used for bootstrap and benchmark tasks."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import math
from pathlib import Path
import random

import numpy as np


@dataclass(frozen=True)
class ExternalSolver:
    name: str


def external_descriptor(name):
    if name != "lshade":
        raise ValueError(f"Unsupported external solver: {name}")
    return {
        "name": name, "distribution": "pyade-python", "version": "1.1",
        "callable": "pyade.lshade.apply", "defaults": "pyade.lshade.get_default_params(D)",
        "population_size": "18*D", "memory_size": 6,
        "bounds": "task", "max_evals": "task", "seed": "task",
        "source": "pyade-python 1.1 distribution (Stage A Windows EAO installation)",
        "sha256": {
            "lshade.py": "c23b501e9244b7cf53ff46848ef0fd5320d01681c591a1ead0595908dc402349",
            "commons.py": "dabe5a1c1981e232c14d30e6517677622d9fe793e4c9c6b289bcb3fc735e46bd",
        },
    }


@lru_cache(maxsize=1)
def load_external(name):
    descriptor = external_descriptor(name)
    try:
        installed = version(descriptor["distribution"])
        from pyade import lshade
    except ImportError as exc:
        raise ImportError("L-SHADE requires the verified pyade-python 1.1 distribution. "
                          "See the optional L-SHADE setup in README.md.") from exc
    if installed != descriptor["version"]:
        raise ValueError("Expected pyade-python 1.1")
    for filename, expected in descriptor["sha256"].items():
        path = Path(lshade.__file__).with_name(filename)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected PyADE source: {path}")
    return lshade


def run_external(name, problem, dimension, lower, upper, budget, seed):
    """Use the task's continuous objective and count every call made by apply."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    minimum, maximum, evaluations = math.inf, -math.inf, 0

    def objective(x):
        nonlocal minimum, maximum, evaluations
        value = float(problem.test(x))
        evaluations += 1
        if not math.isfinite(value):
            raise ValueError("Nonfinite external objective")
        minimum = min(minimum, value)
        maximum = max(maximum, value)
        return value

    try:
        algorithm = load_external(name)
        params = algorithm.get_default_params(dimension)
        params.update(bounds=np.tile([lower, upper], (dimension, 1)), func=objective,
                      max_evals=budget, seed=seed)
        best_x, best_f = algorithm.apply(**params)
        if np.shape(best_x) != (dimension,) or float(best_f) != minimum:
            raise ValueError("External result disagrees with observed evaluations")
        return best_x, float(best_f), maximum, evaluations
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
