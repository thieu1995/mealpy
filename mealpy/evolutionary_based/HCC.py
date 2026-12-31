"""Hierarchical Cooperative Coevolution."""

from mealpy.evolutionary_based._cooperative import BlockSearch
from mealpy.evolutionary_based._limited import LimitedCMA
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo


class OriginalHCC(BlockSearch, LimitedCMA, Optimizer):
    """
    Hierarchical Cooperative Coevolution (HCC).

    Alternate full-space LM-CMA updates with blockwise CMA-ES and feed improvements back
    into the upper distribution.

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

    OPT_INFO = OptInfo(name="Hierarchical Cooperative Coevolution", year=2016, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, sigma: float = 1.0, block_size: int = 30, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 1e10))
        self.block_size = self.validator.check_int("block_size", block_size, [1, 100000])
        self.set_parameters(["epoch", "pop_size", "sigma", "block_size"])

    subsample = True

    def before_main_loop(self):
        super().before_main_loop()
        self._init_blocks()
        self.upper = self.pop

    def _sample(self, index):
        return self._rademacher(index)

    def _step(self, epoch):
        self.pop = self.upper
        super()._step(epoch)
        self.upper = self.pop
        before = self._cost(self._record)
        self._sweep()
        if self._cost(self._record) < before:
            self.mean = self._record.solution.copy()
