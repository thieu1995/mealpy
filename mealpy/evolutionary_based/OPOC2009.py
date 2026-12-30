"""(1+1) Cholesky CMA-ES (2009)."""

from mealpy.evolutionary_based._strategy import OnePlusOne, rank_update
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalOPOC2009(OnePlusOne, Optimizer):
    """
    (1+1) Cholesky CMA-ES (2009) (OPOC2009).

    Use a cumulated path and simultaneously update the covariance factor and its
    inverse.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 1.0.

    References
    ----------
    Suttorp et al. (2009). https://link.springer.com/article/10.1007/s10994-009-5102-1
    """

    OPT_INFO = OptInfo(name="(1+1) Cholesky CMA-ES (2009)", year=2009, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma"])

    def _positive(self, change, z, decay):
        self.factor, self.inverse = rank_update(self.factor, self.inverse, self.pc, decay, self.rate)
