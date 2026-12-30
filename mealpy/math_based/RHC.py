"""Random Hill Climber."""

from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalRHC(ContinuousSearch, Optimizer):
    """
    Random Hill Climber (RHC).

    Perturb the incumbent with isotropic Gaussian noise and reject uphill moves in
    cost.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 0.5.

    References
    ----------
    Russell and Norvig (2021). https://aima.cs.berkeley.edu/
    """

    OPT_INFO = OptInfo(name="Random Hill Climber", year=2021, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma"])

    def _step(self, epoch):
        parent = self.pop[0]
        trial = self._one(parent.solution + self.generator.normal(0., self.sigma, self.dim))
        self.pop[0] = min(parent, trial, key=self._cost)
