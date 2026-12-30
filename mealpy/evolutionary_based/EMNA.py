"""Estimation of Multivariate Normal Algorithm."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalEMNA(ContinuousSearch, Optimizer):
    """
    Estimation of Multivariate Normal Algorithm (EMNA).

    Fit the full sample covariance of selected parents before drawing an independent
    generation.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 50.

    References
    ----------
    Larrañaga et al. (2002). https://link.springer.com/book/10.1007/978-1-4615-1539-5
    """

    OPT_INFO = OptInfo(name="Estimation of Multivariate Normal Algorithm", year=2002, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def _step(self, epoch):
        elite = self._positions(self._rank(self.pop)[:self.pop_size // 2])
        self.mean = elite.mean(axis=0)
        self.cov = np.atleast_2d(np.cov(elite.T))
        self.pop = self._batch(self.generator.multivariate_normal(self.mean, self.cov, self.pop_size))
