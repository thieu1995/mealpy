import numpy as np
import pytest

from mealpy import FloatVar


def sphere(solution):
    return np.sum(solution ** 2)


@pytest.fixture
def sphere_problem():
    """Return a fresh minimization problem with five distinct coordinate ranges."""
    return {
        "obj_func": sphere,
        "bounds": FloatVar(lb=[-10, -15, -4, -2, -8], ub=[10, 15, 12, 8, 20]),
        "minmax": "min",
        "log_to": None,
    }
