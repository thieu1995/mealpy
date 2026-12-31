"""Generalized Pattern Search."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalGeneralizedPS(ContinuousSearch, Optimizer):
    """
    Generalized Pattern Search (GPS).

    Poll a positive spanning set opportunistically, promoting the last successful
    direction.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 0.5.
    gamma : float
        Step contraction factor. Default is 0.5.

    References
    ----------
    Torczon (1997). https://doi.org/10.1137/S1052623493250780
    """

    OPT_INFO = OptInfo(name="Generalized Pattern Search", year=1997, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 0.5, gamma: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.gamma = self.validator.check_float("gamma", gamma, (0., 1.))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma", "gamma"])

    def before_main_loop(self):
        self.step = self.sigma
        axes, _ = np.linalg.qr(self.generator.normal(size=(self.dim, self.dim)))
        self.directions = list(axes) + [-axes.sum(axis=0)]

    def _step(self, epoch):
        for i, direction in enumerate(self.directions):
            trial = self._one(self.pop[0].solution + self.step * direction)
            if self._cost(trial) < self._cost(self.pop[0]):
                self.pop[0] = trial
                self.directions.insert(0, self.directions.pop(i))
                return
        self.step *= self.gamma
