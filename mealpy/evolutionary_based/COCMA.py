"""Cooperative Coevolutionary Covariance Matrix Adaptation."""

from mealpy.evolutionary_based._cooperative import BlockSearch
from mealpy.utils.continuous import ContinuousSearch
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalCOCMA(BlockSearch, ContinuousSearch, Optimizer):
    """
    Cooperative Coevolutionary Covariance Matrix Adaptation (COCMA).

    Optimize successive blocks with independent CMA-ES distributions, using the current best
    vector for the other variables.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 20.
    sigma : float
        Initial step size in decision units. Default is 1.0.
    block_size : int
        Number of consecutive variables per subproblem. Default is 30.

    References
    ----------
    Mei et al. (2016). https://dl.acm.org/doi/10.1145/2791291
    """

    OPT_INFO = OptInfo(name="Cooperative Coevolutionary Covariance Matrix Adaptation", year=2016, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, block_size: int = 30, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.block_size = self.validator.check_int("block_size", block_size, [1, 100000])
        self.set_parameters(["epoch", "pop_size", "sigma", "block_size"])

    def before_main_loop(self):
        self._init_blocks()

    def _step(self, epoch):
        self._sweep()
