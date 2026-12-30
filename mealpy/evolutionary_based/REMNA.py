"""Reweighted Estimation of Multivariate Normal Algorithm."""

import numpy as np
from scipy.special import softmax
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalREMNA(ContinuousSearch, Optimizer):
    """
    Reweighted Estimation of Multivariate Normal Algorithm (REMNA).

    Expand the displacement of rare selected samples in proportion to their inverse
    density under the previous Gaussian.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 50.

    References
    ----------
    Teytaud et al. (2009). https://doi.org/10.1145/1569901.1569964
    """

    OPT_INFO = OptInfo(name="Reweighted Estimation of Multivariate Normal Algorithm", year=2009, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def before_main_loop(self):
        x = self._positions()
        self.mean = x.mean(axis=0)
        self.cov = np.atleast_2d(np.cov(x.T))

    def _step(self, epoch):
        elite = self._positions(self._rank(self.pop)[:self.pop_size // 2])
        centered = elite - self.mean
        distance = np.sum((centered @ np.linalg.pinv(self.cov)) * centered, axis=1)
        adjusted = elite + softmax(0.5 * distance)[:, None] * centered
        self.mean = adjusted.mean(axis=0)
        self.cov = np.atleast_2d(np.cov(adjusted.T))
        self.pop = self._batch(self.generator.multivariate_normal(self.mean, self.cov, self.pop_size))
