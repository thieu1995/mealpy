#!/usr/bin/env python
# Created by "Thieu" at 21:05, 16/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from mealpy import SBO
import pytest


pytestmark = pytest.mark.parametrize("optimizer", [SBO.OriginalSBO, SBO.DevSBO], ids=lambda cls: cls.__name__)


@pytest.mark.parametrize("epoch", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_epoch(optimizer, epoch):
    with pytest.raises(ValueError):
        optimizer(epoch=epoch, pop_size=50)


@pytest.mark.parametrize("pop_size", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_pop_size(optimizer, pop_size):
    with pytest.raises(ValueError):
        optimizer(epoch=10, pop_size=pop_size)


@pytest.mark.parametrize("alpha", [None, "hello", -1.0, [10], (0, 9), -0.01])
def test_rejects_invalid_alpha(optimizer, alpha):
    with pytest.raises(ValueError):
        optimizer(epoch=10, pop_size=50, alpha=alpha)


@pytest.mark.parametrize("p_m", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_p_m(optimizer, p_m):
    with pytest.raises(ValueError):
        optimizer(epoch=10, pop_size=50, p_m=p_m)


@pytest.mark.parametrize("psw", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_psw(optimizer, psw):
    with pytest.raises(ValueError):
        optimizer(epoch=10, pop_size=50, psw=psw)
