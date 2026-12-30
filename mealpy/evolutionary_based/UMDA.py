"""Univariate Marginal Distribution Algorithm."""

from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalUMDA(ContinuousSearch, Optimizer):
    """
    Univariate Marginal Distribution Algorithm (UMDA).

    Estimate one normal distribution per coordinate from the best half of the
    population.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 50.

    References
    ----------
    Mühlenbein et al. (2002). https://www.sciencedirect.com/science/article/pii/S0304397502000981
    """

    OPT_INFO = OptInfo(name="Univariate Marginal Distribution Algorithm", year=2002, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def _step(self, epoch):
        elite = self._positions(self._rank(self.pop)[:self.pop_size // 2])
        self.mean = elite.mean(axis=0)
        self.scale = elite.std(axis=0)
        self.pop = self._batch(self.generator.normal(self.mean, self.scale, (self.pop_size, self.dim)))
