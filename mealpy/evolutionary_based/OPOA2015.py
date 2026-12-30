"""Active (1+1) CMA-ES (2015)."""

import numpy as np
from mealpy.evolutionary_based._strategy import OnePlusOne, chol_update
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalOPOA2015(OnePlusOne, Optimizer):
    """
    Active (1+1) CMA-ES (2015) (OPOA2015).

    Update a triangular factor directly with positive evolution-path updates and negative
    rejected steps.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    sigma : float
        Initial step size in decision units. Default is 1.0.

    References
    ----------
    Krause et al. (2015). https://dl.acm.org/doi/abs/10.1145/2725494.2725496
    """

    OPT_INFO = OptInfo(name="Active (1+1) CMA-ES (2015)", year=2015, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, sigma: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "sigma"])

    def _positive(self, change, z, decay):
        self.factor *= np.sqrt(decay)
        chol_update(self.factor, np.sqrt(self.rate) * self.pc)

    def _negative(self, change, weight):
        self.factor *= np.sqrt(1 + weight)
        chol_update(self.factor, np.sqrt(weight) * change, -1)
