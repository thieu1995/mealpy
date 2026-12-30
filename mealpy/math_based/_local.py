"""Bound-aware derivatives and line searches shared by numerical optimizers."""

import numpy as np
from mealpy.utils.real_operators import NumericSearch
from mealpy.utils.space import FloatVar


def require_real(problem):
    if not all(isinstance(var, FloatVar) for var in problem.bounds):
        raise ValueError("Use FloatVar bounds for continuous local search.")


def cost(model, agent):
    return agent.target.fitness if model.problem.minmax == "min" else -agent.target.fitness


def derivative(model, x, function):
    """Differentiate a scalar or vector function without leaving the box."""
    columns = []
    for j, value in enumerate(x):
        h = np.cbrt(np.finfo(float).eps) * max(1., abs(value))
        lo, hi = np.array(x, dtype=float), np.array(x, dtype=float)
        lo[j] = max(value - h, model.problem.lb[j])
        hi[j] = min(value + h, model.problem.ub[j])
        width = hi[j] - lo[j]
        if width == 0:
            columns.append(np.zeros_like(function(x)))
        else:
            columns.append((function(hi) - function(lo)) / width)
    return np.stack(columns, axis=-1)


def gradient(model, x):
    """Gradient of the scalar fitness, expressed in minimization coordinates."""
    callback = getattr(model.problem, "gradient", None)
    if callback is None:
        g = derivative(model, x, lambda z: model.get_target(z).fitness)
    else:
        g = np.asarray(callback(x), dtype=float)
    if g.shape != (model.problem.n_dims,) or not np.all(np.isfinite(g)):
        raise ValueError("gradient(x) must return a finite vector of length n_dims.")
    return g if model.problem.minmax == "min" else -g


def decay(validator, name, value):
    return validator.check_float(name, value, [0, np.nextafter(1., 0.)])


def bfgs_update(matrix, step, change, damp=False):
    """Hessian form of BFGS with optional Powell damping."""
    projected = matrix @ step
    curvature = step @ projected
    if curvature <= np.finfo(float).eps:
        return matrix
    product = step @ change
    if damp and product < 0.2 * curvature:
        weight = 0.8 * curvature / (curvature - product)
        change = weight * change + (1 - weight) * projected
        product = step @ change
    if product <= np.finfo(float).eps:
        return matrix
    return matrix - np.outer(projected, projected) / curvature + np.outer(change, change) / product


class LocalSearch(NumericSearch):
    """One initial point and one sequential update per epoch."""

    def __init__(self, epoch, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch"])

    def initialize_variables(self):
        require_real(self.problem)


class Backtracking(LocalSearch):
    """Armijo search along a feasible descent direction."""

    def __init__(self, epoch: int = 1000, beta: float = 0.6, sigma: float = 0.4, **kwargs):
        super().__init__(epoch, **kwargs)
        self.beta = self.validator.check_float("beta", beta, (0, 1))
        self.sigma = self.validator.check_float("sigma", sigma, (0, 0.5))
        self.set_parameters(["epoch", "beta", "sigma"])

    def direction(self, epoch, grad):
        return -grad

    def evolve(self, epoch):
        parent = self.pop[0]
        grad = gradient(self, parent.solution)
        direction = self.direction(epoch, grad)
        # Project before testing descent. A bound can block the useful part
        # of a conjugate or quasi-Newton direction.
        direction = self.correct_solution(parent.solution + direction) - parent.solution
        if grad @ direction >= 0:
            direction = -grad
        for m in range(21):
            x = self.correct_solution(parent.solution + self.beta ** m * direction)
            step = x - parent.solution
            if not np.any(step):
                break
            child = self.generate_agent(x)
            if cost(self, child) <= cost(self, parent) + self.sigma * (grad @ step):
                self.pop[0] = child
                break
