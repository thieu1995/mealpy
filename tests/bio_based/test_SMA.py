#!/usr/bin/env python
# Created by "Thieu" at 00:15, 17/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from mealpy import SMA
import pytest


pytestmark = pytest.mark.parametrize("optimizer", [SMA.OriginalSMA, SMA.DevSMA], ids=lambda cls: cls.__name__)


@pytest.mark.parametrize("epoch", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_epoch(optimizer, epoch):
    with pytest.raises(ValueError):
        optimizer(epoch=epoch, pop_size=50)


@pytest.mark.parametrize("pop_size", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_pop_size(optimizer, pop_size):
    with pytest.raises(ValueError):
        optimizer(epoch=10, pop_size=pop_size)


@pytest.mark.parametrize("p_t", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_p_t(optimizer, p_t):
    with pytest.raises(ValueError):
        optimizer(epoch=10, pop_size=50, p_t=p_t)
