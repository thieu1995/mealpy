"""Rechenberg (1+1) Evolution Strategy."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalRES(ContinuousSearch, Optimizer):
    """
    Rechenberg (1+1) Evolution Strategy (RES).

    Apply the one-fifth success rule to Gaussian mutations of a single
    incumbent.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 1.0.

    References
    ----------
    Rechenberg (see Auger et al., 2022) (1973). https://dl.acm.org/doi/10.1145/3511282.3511283
    """

    OPT_INFO = OptInfo(name="Rechenberg (1+1) Evolution Strategy", year=1973, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma"])

    def before_main_loop(self):
        self.step = self.sigma

    def _step(self, epoch):
        trial = self._one(self.pop[0].solution + self.generator.normal(0., self.step, self.dim))
        success = self._cost(trial) < self._cost(self.pop[0])
        if success:
            self.pop[0] = trial
        self.step = np.clip(self.step * np.exp((success - 0.2) / np.sqrt(self.dim + 1)), 1e-16, 1e12)
