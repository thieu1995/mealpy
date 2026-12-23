import numpy as np
import pytest

from mealpy.utils.space import TransferBinaryVar, TransferBoolVar


@pytest.mark.parametrize("var_class", [TransferBinaryVar, TransferBoolVar])
def test_transfer_var_keeps_the_requested_lower_bound(var_class):
    var = var_class(n_vars=3, lb=-8.0, ub=8.0)

    assert np.array_equal(var.lb, np.array([-8.0, -8.0, -8.0]))
    assert np.array_equal(var.ub, np.array([8.0, 8.0, 8.0]))


@pytest.mark.parametrize("var_class", [TransferBinaryVar, TransferBoolVar])
def test_transfer_var_keeps_a_custom_lower_bound(var_class):
    var = var_class(n_vars=2, lb=-2.5, ub=3.5)

    assert np.array_equal(var.lb, np.array([-2.5, -2.5]))
    assert np.array_equal(var.ub, np.array([3.5, 3.5]))
