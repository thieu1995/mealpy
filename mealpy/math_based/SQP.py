"""Sequential quadratic programming with an L1 merit function."""

import numpy as np
from scipy.optimize import minimize, nnls

from mealpy.optimizer import Optimizer
from mealpy.math_based._local import LocalSearch, bfgs_update, cost, derivative, gradient
from mealpy.utils.constraints import FeasibilityMixin
from mealpy.utils.opt_info import OptInfo


class OriginalSQP(FeasibilityMixin, LocalSearch, Optimizer):
    """
    Sequential Quadratic Programming with a damped BFGS update.

    Supply real bounds, an objective and optional constraints(x) <= 0.
    Optional gradient(x) and jacobian(x) provide exact derivatives of the
    objective and inequalities. Otherwise bounded finite differences are
    used. SciPy solves the quadratic subproblem only. The outer method uses
    a damped BFGS update of the Lagrangian Hessian and an L1 line search.
    Ranking tolerates total residuals up to 1e-9 at active constraints.

    References
    ----------
    Powell, M. J. D. (1978). A fast algorithm for nonlinearly constrained
    optimization calculations. Numerical Analysis, 144–157.
    https://doi.org/10.1007/BFb0067703
    """

    OPT_INFO = OptInfo(name="Sequential Quadratic Programming", year=1978, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 100, **kwargs):
        super().__init__(epoch, **kwargs)

    def initialize_variables(self):
        super().initialize_variables()
        self.hessian = np.eye(self.problem.n_dims)
        self.penalty = 1.25

    @staticmethod
    def _key(agent, minmax):
        violation, value = FeasibilityMixin._key(agent, minmax)
        return (0. if violation <= 1e-9 else violation), value

    def _jacobian(self, agent):
        x = agent.solution
        if not agent.residuals.size:
            return np.empty((0, len(x)))
        function = getattr(self.problem, "jacobian", None)
        matrix = derivative(self, x, self._constraints) if function is None else np.atleast_2d(function(x))
        if matrix.shape != (len(agent.residuals), len(x)) or not np.isfinite(matrix).all():
            raise ValueError("jacobian(x) must have one finite row per constraint.")
        return matrix

    def _subproblem(self, agent, grad, jac):
        x, residuals = agent.solution, agent.residuals
        constraints = []
        if residuals.size:
            constraints.append(dict(type="ineq", fun=lambda step: -residuals - jac @ step, jac=lambda step: -jac))
        result = minimize(lambda p: grad @ p + 0.5 * p @ self.hessian @ p, np.zeros(len(x)),
                          jac=lambda p: grad + self.hessian @ p, method="SLSQP", constraints=constraints,
                          bounds=list(zip(self.problem.lb - x, self.problem.ub - x)), options={"ftol": 1e-12})
        if not result.success:
            # An infeasible linearization can occur far from the feasible set.
            step = -jac.T @ np.maximum(residuals, 0) if agent.violation else -grad
            return self.correct_solution(x + step) - x, np.zeros_like(residuals)
        step = result.x
        active = residuals + jac @ step >= -1e-7
        multipliers = np.zeros_like(residuals)
        if active.any():
            multipliers[active] = nnls(jac[active].T, -grad - self.hessian @ step)[0]
            self.penalty = max(self.penalty, multipliers.max() + 0.1)
        return step, multipliers

    def evolve(self, epoch):
        parent = self.pop[0]
        grad = gradient(self, parent.solution)
        jac = self._jacobian(parent)
        direction, multipliers = self._subproblem(parent, grad, jac)
        slope = grad @ direction - self.penalty * parent.violation
        merit = cost(self, parent) + self.penalty * parent.violation
        for m in range(21):
            alpha = 0.5 ** m
            x = self.correct_solution(parent.solution + alpha * direction)
            if np.array_equal(x, parent.solution):
                break
            trial = self.generate_agent(x)
            if cost(self, trial) + self.penalty * trial.violation <= merit + 0.1 * alpha * slope:
                change = gradient(self, x) - grad + (self._jacobian(trial) - jac).T @ multipliers
                self.hessian = bfgs_update(self.hessian, x - parent.solution, change, damp=True)
                self.pop[0] = trial
                break
