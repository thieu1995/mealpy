#!/usr/bin/env python
# Created by "Thieu" at 18:13, 16/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from mealpy import EOA
import pytest


@pytest.mark.parametrize("epoch", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_epoch(epoch):
    with pytest.raises(ValueError):
        EOA.OriginalEOA(epoch=epoch, pop_size=50)


@pytest.mark.parametrize("pop_size", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_pop_size(pop_size):
    with pytest.raises(ValueError):
        EOA.OriginalEOA(epoch=10, pop_size=pop_size)


@pytest.mark.parametrize("p_c", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_p_c(p_c):
    with pytest.raises(ValueError):
        EOA.OriginalEOA(epoch=10, pop_size=50, p_c=p_c)


@pytest.mark.parametrize("p_m", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_p_m(p_m):
    with pytest.raises(ValueError):
        EOA.OriginalEOA(epoch=10, pop_size=50, p_m=p_m)


@pytest.mark.parametrize("n_best", [None, "hello", -1.0, [10], (0, 9), 1, 50, 100, 1.6])
def test_rejects_invalid_n_best(n_best):
    with pytest.raises(ValueError):
        EOA.OriginalEOA(epoch=10, pop_size=50, n_best=n_best)


@pytest.mark.parametrize("alpha", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        EOA.OriginalEOA(epoch=10, pop_size=50, alpha=alpha)


@pytest.mark.parametrize("beta", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_beta(beta):
    with pytest.raises(ValueError):
        EOA.OriginalEOA(epoch=10, pop_size=50, beta=beta)


@pytest.mark.parametrize("gama", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_gama(gama):
    with pytest.raises(ValueError):
        EOA.OriginalEOA(epoch=10, pop_size=50, gama=gama)
