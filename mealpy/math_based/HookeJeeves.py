"""Hooke-Jeeves Pattern Search."""

from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalHookeJeeves(ContinuousSearch, Optimizer):
    """
    Hooke-Jeeves Pattern Search (HJ).

    Follow a successful exploratory sweep by a pattern move along the displacement
    between successive bases.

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
    Hooke and Jeeves (1961). https://doi.org/10.1145/321062.321069
    """

    OPT_INFO = OptInfo(name="Hooke-Jeeves Pattern Search", year=1961, difficulty="medium", kind="original")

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

    def _explore(self, base):
        for j in range(self.dim):
            for sign in (1, -1):
                x = base.solution.copy()
                x[j] += sign * self.step
                trial = self._one(x)
                if self._cost(trial) < self._cost(base):
                    base = trial
                    break
        return base

    def _step(self, epoch):
        base = self.pop[0]
        trial = self._explore(base)
        if trial is base:
            self.step *= self.gamma
        else:
            pattern = self._one(2 * trial.solution - base.solution)
            self.pop[0] = min(trial, self._explore(pattern), key=self._cost)
