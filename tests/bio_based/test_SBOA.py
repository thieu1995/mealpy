#!/usr/bin/env python
# Created by "Thieu" at 13:00, 05/01/2026 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

from mealpy import SBOA
import pytest


@pytest.mark.parametrize("epoch", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_epoch(epoch):
    with pytest.raises(ValueError):
        SBOA.OriginalSBOA(epoch=epoch, pop_size=50)


@pytest.mark.parametrize("pop_size", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_pop_size(pop_size):
    with pytest.raises(ValueError):
        SBOA.OriginalSBOA(epoch=10, pop_size=pop_size)
