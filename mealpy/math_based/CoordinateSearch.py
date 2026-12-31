"""Coordinate Search."""

from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalCoordinateSearch(ContinuousSearch, Optimizer):
    """
    Coordinate Search (CS).

    Poll both signs of each axis and accept the first improvement before advancing to the
    next coordinate.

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
    Fermi and Metropolis (1952). https://www.osti.gov/servlets/purl/4377177
    """

    OPT_INFO = OptInfo(name="Coordinate Search", year=1952, difficulty="medium", kind="original")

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

    def _step(self, epoch):
        start = self.pop[0]
        for j in range(self.dim):
            for sign in (-1, 1):
                x = self.pop[0].solution.copy()
                x[j] += sign * self.step
                trial = self._one(x)
                if self._cost(trial) < self._cost(self.pop[0]):
                    self.pop[0] = trial
                    break
        if self.pop[0] is start:
            self.step *= self.gamma
