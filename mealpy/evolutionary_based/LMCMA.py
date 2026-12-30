"""Limited-Memory Covariance Matrix Adaptation."""

from mealpy.evolutionary_based._limited import LimitedCMA
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalLMCMA(LimitedCMA, Optimizer):
    """
    Limited-Memory Covariance Matrix Adaptation (LMCMA).

    Use mirrored Rademacher vectors and random suffixes of a periodically refreshed path
    archive.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 20.
    sigma : float
        Initial step size in decision units. Default is 1.0.

    References
    ----------
    Loshchilov (2017). https://direct.mit.edu/evco/article-abstract/25/1/143/1041/LM-CMA-An-Alternative-to-L-BFGS-for-Large-Scale
    """

    OPT_INFO = OptInfo(name="Limited-Memory Covariance Matrix Adaptation", year=2017, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.set_parameters(["epoch", "pop_size", "sigma"])

    subsample = True

    def _sample(self, index):
        return self._rademacher(index)
