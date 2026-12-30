"""Adaptive Estimation of Multivariate Normal Algorithm."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalAEMNA(ContinuousSearch, Optimizer):
    """
    Adaptive Estimation of Multivariate Normal Algorithm (AEMNA).

    Maintain the elite Gaussian incrementally by removing the worst selected member and
    inserting one successful sample.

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

    OPT_INFO = OptInfo(name="Adaptive Estimation of Multivariate Normal Algorithm", year=2002, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def before_main_loop(self):
        self.pop = self._rank(self.pop)
        self.count = self.pop_size // 2
        elite = self._positions(self.pop[:self.count])
        self.mean = elite.mean(axis=0)
        self.cov = np.atleast_2d(np.cov(elite.T))

    def _step(self, epoch):
        trial = self._one(self.generator.multivariate_normal(self.mean, self.cov))
        worst = self.pop[self.count - 1]
        if self._cost(trial) < self._cost(worst):
            delta = (trial.solution - worst.solution) / self.count
            old = worst.solution - self.mean
            new = trial.solution - self.mean
            self.cov += (np.outer(new, new) - np.outer(old, old) - self.count * np.outer(delta, delta)) / (self.count - 1)
            self.mean += delta
            self.pop[self.count - 1] = trial
            self.pop = self._rank(self.pop)
