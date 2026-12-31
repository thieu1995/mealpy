"""Annealed Random Hill Climber."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalARHC(ContinuousSearch, Optimizer):
    """
    Annealed Random Hill Climber (ARHC).

    Apply a fixed-temperature Metropolis test to Gaussian mutations of the current
    point.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 0.5.
    temp : float
        Initial temperature. Default is 1.0.

    References
    ----------
    Russell and Norvig (2021). https://aima.cs.berkeley.edu/
    """

    OPT_INFO = OptInfo(name="Annealed Random Hill Climber", year=2021, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 0.5, temp: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.temp = self.validator.check_float("temp", temp, (0., 1e12))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma", "temp"])

    def _step(self, epoch):
        parent = self.pop[0]
        trial = self._one(parent.solution + self.generator.normal(0., self.sigma, self.dim))
        change = self._cost(trial) - self._cost(parent)
        if change <= 0 or self.generator.random() < np.exp(-change / self.temp):
            self.pop[0] = trial
