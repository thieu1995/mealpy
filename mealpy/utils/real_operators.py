"""Numerical search spaces and real-coded evolutionary operators."""

import numpy as np
from mealpy.utils.space import IntegerVar


class NumericSearch:
    """Prepare numeric starting rows and respect integer coordinates after a move."""

    def before_initialization(self, starting_solutions=None):
        if starting_solutions is not None:
            starts = np.asarray(starting_solutions, dtype=float)
            if starts.shape != (self.pop_size, self.problem.n_dims) or not np.isfinite(starts).all():
                raise ValueError("starting_solutions must be a finite array of shape (pop_size, n_dims).")
            starting_solutions = np.array([self.correct_solution(x) for x in starts])
        super().before_initialization(starting_solutions)

    def correct_solution(self, solution):
        result = super().correct_solution(solution)
        start = 0
        for bound in self.problem.bounds:
            end = start + bound.n_vars
            if isinstance(bound, IntegerVar):
                result[start:end] = bound.round(result[start:end])
            start = end
        return result


def sbx(generator, left, right, index=20, swap=True):
    """Simulated binary crossover of two vectors or batches of parent pairs."""
    u = generator.random(left.shape)
    spread = np.where(u <= 0.5, 2 * u, 1 / (2 * (1 - u))) ** (1 / (index + 1))
    if swap:
        spread *= generator.choice([-1, 1], size=left.shape)
    spread[generator.random(left.shape) < 0.5] = 1
    delta = (left - right) * (spread - 1) / 2
    return np.clip(left + delta, 0, 1), np.clip(right - delta, 0, 1)


def polynomial_mutation(generator, x, index=20):
    """Bounded polynomial mutation with one expected mutation per vector."""
    mask = generator.random(x.shape) < 1 / x.shape[-1]
    u = generator.random(x.shape)
    lower = 2 * u + (1 - 2 * u) * (1 - x) ** (index + 1)
    upper = 2 * (1 - u) + (2 * u - 1) * x ** (index + 1)
    step = np.where(u < 0.5, -1., 1.) * (1 - np.where(u < 0.5, lower, upper) ** (1 / (index + 1)))
    return np.clip(x + mask * step, 0, 1)
