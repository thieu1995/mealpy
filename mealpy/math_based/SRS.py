"""Simple Random Search."""

from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalSRS(ContinuousSearch, Optimizer):
    """
    Simple Random Search (SRS).

    Move the sampling center partway toward a random proposal or the incumbent and decay
    the perturbation scale.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 0.5.
    alpha : float
        Interpolation weight. Default is 0.3.
    beta : float
        Exploration probability. Default is 0.0.
    gamma : float
        Step contraction factor. Default is 0.99.

    References
    ----------
    Rosenstein et al. (2002). https://ieeexplore.ieee.org/abstract/document/1013595
    """

    OPT_INFO = OptInfo(name="Simple Random Search", year=2002, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 0.5, alpha: float = 0.3, beta: float = 0.0, gamma: float = 0.99, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.alpha = self.validator.check_float("alpha", alpha, (0., 1.))
        self.beta = self.validator.check_float("beta", beta, [0., 1.])
        self.gamma = self.validator.check_float("gamma", gamma, (0., 1.))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma", "alpha", "beta", "gamma"])

    def before_main_loop(self):
        self.center = self.pop[0].solution.copy()
        self.step = self.sigma

    def _step(self, epoch):
        trial = self._one(self.center + self.generator.normal(0., self.step, self.dim))
        target = trial if self.generator.random() < self.beta else self._record
        self.center += self.alpha * (target.solution - self.center)
        self.step = max(min(self.sigma, 0.01), self.gamma * self.step)
        self.pop[0] = trial
