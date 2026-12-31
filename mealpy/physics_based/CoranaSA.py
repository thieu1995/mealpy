"""Corana Simulated Annealing."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalCoranaSA(ContinuousSearch, Optimizer):
    """
    Corana Simulated Annealing (CSA).

    An epoch sweeps the axes. Tune proposal widths toward 40–60 percent acceptance and
    restart at the best point on cooling.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 0.5.
    temp : float
        Initial temperature. Default is 1.0.
    window : int
        Sweeps per adjustment. Default is 20.
    period : int
        Adjustments per cooling step. Default is 100.

    References
    ----------
    Corana et al. (1987). https://dl.acm.org/doi/abs/10.1145/29380.29864
    """

    OPT_INFO = OptInfo(name="Corana Simulated Annealing", year=1987, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 0.5, temp: float = 1.0, window: int = 20, period: int = 100, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.temp = self.validator.check_float("temp", temp, (0., 1e12))
        self.window = self.validator.check_int("window", window, [1, 10000])
        self.period = self.validator.check_int("period", period, [1, 10000])
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma", "temp", "window", "period"])

    def before_main_loop(self):
        self.width = np.full(self.dim, self.sigma)
        self.accepted = np.zeros(self.dim)
        self.temperature = self.temp

    def _step(self, epoch):
        for j in range(self.dim):
            parent = self.pop[0]
            x = parent.solution.copy()
            x[j] = self.generator.uniform(max(self.lb[j], x[j] - self.width[j]), min(self.ub[j], x[j] + self.width[j]))
            trial = self._one(x)
            change = self._cost(trial) - self._cost(parent)
            if change <= 0 or self.generator.random() < np.exp(-change / self.temperature):
                self.pop[0] = trial
                self.accepted[j] += 1
        if epoch % self.window == 0:
            rate = self.accepted / self.window
            self.width *= (1 + 5 * np.maximum(rate - 0.6, 0.)) / (1 + 5 * np.maximum(0.4 - rate, 0.))
            self.width = np.minimum(self.width, self.ub - self.lb)
            self.accepted.fill(0.)
            if epoch % (self.period * self.window) == 0:
                self.temperature = max(1e-200, 0.85 * self.temperature)
                self.pop[0] = self._record.copy()
