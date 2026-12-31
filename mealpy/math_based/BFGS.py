"""Broyden–Fletcher–Goldfarb–Shanno quasi-Newton method."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.math_based._local import Backtracking, bfgs_update
from mealpy.utils.opt_info import OptInfo


class OriginalBFGS(Backtracking, Optimizer):
    """
    BFGS with a dense Hessian approximation and Armijo backtracking.

    beta controls step reduction and sigma controls sufficient decrease.
    Storage is quadratic in the number of variables. Each gradient difference
    updates the Hessian only when the curvature condition is satisfied.

    References
    ----------
    Shanno, D. F. (1970). Conditioning of quasi-Newton methods for function
    minimization. Mathematics of Computation, 24, 647–656.
    doi:10.1090/S0025-5718-1970-0274029-X

    Goldfarb, D. (1970). A family of variable-metric methods derived by
    variational means. doi:10.1090/S0025-5718-1970-0258249-6
    """

    OPT_INFO = OptInfo(name="Broyden-Fletcher-Goldfarb-Shanno", year=1970, difficulty="medium", kind="original")

    def initialize_variables(self):
        super().initialize_variables()
        self.hessian = np.eye(self.problem.n_dims)
        self.previous_x = None

    def direction(self, epoch, grad):
        x = self.pop[0].solution
        if self.previous_x is not None:
            self.hessian = bfgs_update(self.hessian, x - self.previous_x, grad - self.previous_gradient)
        self.previous_x, self.previous_gradient = x.copy(), grad.copy()
        return np.linalg.solve(self.hessian, -grad)
