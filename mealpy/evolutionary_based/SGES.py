"""Search Gradient-based Evolution Strategy."""

import numpy as np
from mealpy.evolutionary_based._natural import ScoreStrategy
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalSGES(ScoreStrategy, Optimizer):
    """
    Search Gradient-based Evolution Strategy (SGES).

    Use Gaussian log-likelihood scores and a separate variance-reducing baseline per
    parameter.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 100.
    sigma : float
        Initial step size in decision units. Default is 1.0.
    learning_rate : float
        Mean and factor learning rate. Default is 0.01.

    References
    ----------
    Wierstra et al. (2014). https://jmlr.org/papers/v15/wierstra14a.html
    """

    OPT_INFO = OptInfo(name="Search Gradient-based Evolution Strategy", year=2014, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 100, sigma: float = 1.0, learning_rate: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.learning_rate = self.validator.check_float("learning_rate", learning_rate, (0., 2.))
        self.set_parameters(["epoch", "pop_size", "sigma", "learning_rate"])

    def _gradient(self, z, weights):
        scores = self._scores(z)
        squared = scores ** 2
        baseline = (weights @ squared) / np.maximum(squared.sum(axis=0), 1e-30)
        return np.sum(scores * (weights[:, None] - baseline), axis=0)
