#!/usr/bin/env python
# Created by "Thieu" at 19:12, 16/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from mealpy import IWO
import pytest


@pytest.mark.parametrize("epoch", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_epoch(epoch):
    with pytest.raises(ValueError):
        IWO.OriginalIWO(epoch=epoch, pop_size=50)


@pytest.mark.parametrize("pop_size", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_pop_size(pop_size):
    with pytest.raises(ValueError):
        IWO.OriginalIWO(epoch=10, pop_size=pop_size)


@pytest.mark.parametrize("exponent", [None, "hello", -1.0, [10], (0, 9), 1, 50, 100, 1.6])
def test_rejects_invalid_exponent(exponent):
    with pytest.raises(ValueError):
        IWO.OriginalIWO(epoch=10, pop_size=50, exponent=exponent)
