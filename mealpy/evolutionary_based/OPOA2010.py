"""Active (1+1) CMA-ES (2010)."""

from mealpy.evolutionary_based._strategy import OnePlusOne, rank_update
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalOPOA2010(OnePlusOne, Optimizer):
    """
    Active (1+1) CMA-ES (2010) (OPOA2010).

    Downdate the covariance along unsuccessful directions worse than the fifth most
    recent successful ancestor.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 1.0.

    References
    ----------
    Arnold et al. (2010). https://dl.acm.org/doi/abs/10.1145/1830483.1830556
    """

    OPT_INFO = OptInfo(name="Active (1+1) CMA-ES (2010)", year=2010, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma"])

    def _negative(self, change, weight):
        self.factor, self.inverse = rank_update(self.factor, self.inverse, change, 1 + weight, -weight)
