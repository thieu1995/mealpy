#!/usr/bin/env python
# Created by "Thieu" at 00:55, 17/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import pytest

from mealpy import WHO


@pytest.mark.parametrize("epoch", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_epoch(epoch):
    with pytest.raises(ValueError):
        WHO.OriginalWHO(epoch=epoch, pop_size=50)


@pytest.mark.parametrize("pop_size", [None, "hello", -10, [10], (0, 9), 0, float("inf")])
def test_rejects_invalid_pop_size(pop_size):
    with pytest.raises(ValueError):
        WHO.OriginalWHO(epoch=10, pop_size=pop_size)


@pytest.mark.parametrize("p_hi", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_p_hi(p_hi):
    with pytest.raises(ValueError):
        WHO.OriginalWHO(epoch=50, p_hi=p_hi)


@pytest.mark.parametrize("eta", [None, "hello", -1.0, [10], (0, 9), 0, 1, 1.1, -0.01])
def test_rejects_invalid_eta(eta):
    with pytest.raises(ValueError):
        WHO.OriginalWHO(epoch=50, eta=eta)


@pytest.mark.parametrize("n_explore_step", [None, "hello", [10], (0, 9), 1, 50, 100, 1.6])
def test_rejects_invalid_n_explore_step(n_explore_step):
    with pytest.raises(ValueError):
        WHO.OriginalWHO(epoch=50, n_explore_step=n_explore_step)


@pytest.mark.parametrize("n_exploit_step", [None, "hello", -1.0, [10], (0, 9), 1, 50, 100, 1.6])
def test_rejects_invalid_n_exploit_step(n_exploit_step):
    with pytest.raises(ValueError):
        WHO.OriginalWHO(epoch=50, n_exploit_step=n_exploit_step)
