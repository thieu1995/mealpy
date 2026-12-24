#!/usr/bin/env python
# Created by "Thieu" at 00:16, 15/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from mealpy import BBO
import pytest


pytestmark = pytest.mark.parametrize("optimizer", [BBO.OriginalBBO, BBO.DevBBO], ids=lambda cls: cls.__name__)


@pytest.mark.parametrize("epoch", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_epoch(optimizer, epoch):
    with pytest.raises(ValueError):
        optimizer(epoch=epoch, pop_size=50, p_m=0.01, n_elites=2)


@pytest.mark.parametrize("pop_size", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_pop_size(optimizer, pop_size):
    with pytest.raises(ValueError):
        optimizer(epoch=10, pop_size=pop_size, p_m=0.01, n_elites=2)


@pytest.mark.parametrize("p_m", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_p_m(optimizer, p_m):
    with pytest.raises(ValueError):
        optimizer(epoch=10, pop_size=50, p_m=p_m, n_elites=2)


@pytest.mark.parametrize("n_elites", [None, "hello", -1.0, [10], (0, 9), 1, 50, 100, 1.6])
def test_rejects_invalid_n_elites(optimizer, n_elites):
    with pytest.raises(ValueError):
        optimizer(epoch=10, pop_size=50, p_m=0.01, n_elites=n_elites)
