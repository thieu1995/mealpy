"""Fletcher–Reeves nonlinear conjugate gradients."""

from mealpy.optimizer import Optimizer
from mealpy.math_based._local import Backtracking
from mealpy.utils.opt_info import OptInfo


class OriginalFRCG(Backtracking, Optimizer):
    """
    Fletcher–Reeves conjugate gradient with Armijo line search.

    Restart every n_dims iterations and on loss of descent. The parameters
    beta and sigma control line search shrinkage and sufficient decrease.

    References
    ----------
    Fletcher, R. and Reeves, C. M. (1964). Function minimization by conjugate
    gradients. The Computer Journal, 7, 149–154. doi:10.1093/comjnl/7.2.149
    """

    OPT_INFO = OptInfo(name="Fletcher-Reeves Conjugate Gradient", year=1964, difficulty="medium", kind="original")

    def direction(self, epoch, grad):
        squared = grad @ grad
        direction = -grad
        if (epoch - 1) % self.problem.n_dims and self.previous_squared > 0:
            direction = direction + squared / self.previous_squared * self.previous_direction
            if direction @ grad >= 0:
                direction = -grad
        self.previous_squared, self.previous_direction = squared, direction
        return direction
