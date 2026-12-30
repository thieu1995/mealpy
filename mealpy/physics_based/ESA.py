"""Enhanced Simulated Annealing."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalESA(ContinuousSearch, Optimizer):
    """
    Enhanced Simulated Annealing (ESA).

    Sweep a permutation of coordinates and adapt widths and temperature when the stage
    reaches its acceptance or trial quota.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    temp : float
        Initial temperature. Default is 1.0.

    References
    ----------
    Siarry et al. (1997). https://dl.acm.org/doi/abs/10.1145/264029.264043
    """

    OPT_INFO = OptInfo(name="Enhanced Simulated Annealing", year=1997, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, temp: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.temp = self.validator.check_float("temp", temp, (0., 1e12))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "temp"])

    def before_main_loop(self):
        self.temperature = self.temp
        self.width = (self.ub - self.lb) / 4
        self._reset_stage()

    def _reset_stage(self):
        self.accepted = np.zeros(self.dim)
        self.sweeps = 0
        self.total = 0.
        self.low = self._cost(self.pop[0])

    def _step(self, epoch):
        for j in self.generator.permutation(self.dim):
            parent = self.pop[0]
            x = parent.solution.copy()
            offset = self.width[j] * self.generator.choice([-1, 1])
            x[j] += offset if self.lb[j] <= x[j] + offset <= self.ub[j] else -offset
            trial = self._one(x)
            value = self._cost(trial)
            self.total += value
            self.low = min(self.low, value)
            change = value - self._cost(parent)
            if change <= 0 or self.generator.random() < np.exp(-change / self.temperature):
                self.pop[0] = trial
                self.accepted[j] += 1
        self.sweeps += 1
        if self.accepted.sum() >= 12 * self.dim or self.sweeps >= 100:
            rate = self.accepted / self.sweeps
            self.width *= np.where(rate > 0.2, 2., np.where(rate < 0.05, 0.5, 1.))
            self.width = np.minimum(self.width, self.ub - self.lb)
            average = self.total / (self.dim * self.sweeps)
            factor = np.clip(self.low / average, 0.1, 0.9) if average else 0.1
            self.temperature = max(1e-200, self.temperature * factor)
            self._reset_stage()
