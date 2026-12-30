"""Pure Random Search."""

from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalPRS(ContinuousSearch, Optimizer):
    """
    Pure Random Search (PRS).

    Draw independent uniform samples over the entire box, retaining the best evaluation
    in the history.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    pop_size : int
        Initial population size. Default is 20.

    References
    ----------
    Bergstra and Bengio (2012). https://jmlr.org/papers/v13/bergstra12a.html
    """

    OPT_INFO = OptInfo(name="Pure Random Search", year=2012, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 20, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def _step(self, epoch):
        self.pop = self._batch(self.generator.uniform(self.lb, self.ub, (self.pop_size, self.dim)))
