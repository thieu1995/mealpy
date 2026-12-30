"""Original Natural Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._natural import ScoreStrategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalONES(ScoreStrategy, Optimizer):
    """
    Original Natural Evolution Strategy (ONES).

    Estimate the natural gradient by least squares on the Gaussian scores, including an
    intercept.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 100.
    sigma : float
        Initial step size in decision units. Default is 1.0.
    learning_rate : float
        Mean and factor learning rate. Default is 1.0.

    References
    ----------
    Wierstra et al. (2008). https://ieeexplore.ieee.org/document/4631255
    """

    OPT_INFO = OptInfo(name="Original Natural Evolution Strategy", year=2008, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 100, sigma: float = 1.0, learning_rate: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.learning_rate = self.validator.check_float("learning_rate", learning_rate, (0., 2.))
        self.set_parameters(["epoch", "pop_size", "sigma", "learning_rate"])

    def _gradient(self, z, weights):
        design = np.column_stack((self._scores(z), np.ones(len(z))))
        return np.linalg.lstsq(design, weights, rcond=None)[0][:-1]
