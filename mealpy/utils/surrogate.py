"""Small numerical models and experimental designs for expensive optimization."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from mealpy.utils.real_operators import NumericSearch, polynomial_mutation, sbx
from mealpy.utils.space import FloatVar, IntegerVar


def latin_hypercube(generator, n, d):
    """Sample each of the n strata once along every coordinate."""
    strata = np.column_stack([generator.permutation(n) for _ in range(d)])
    return (strata + generator.random((n, d))) / n


def offspring(generator, population, scores):
    """Binary tournament, simulated binary crossover and polynomial mutation."""
    pairs = generator.integers(len(population), size=(2 * ((len(population) + 1) // 2), 2))
    winners = pairs[np.arange(len(pairs)), scores[pairs].argmin(axis=1)]
    parents = population[winners]
    children = np.vstack(sbx(generator, parents[::2], parents[1::2]))
    return polynomial_mutation(generator, children[:len(population)])


class SurrogateSearch(NumericSearch):
    """Keep only true measurements in the public population and archive."""

    initial_multiplier = 2

    def __init__(self, epoch, pop_size, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        if pop_size is not None:
            self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.is_parallelizable = False

    def _default_size(self):
        return max(4, self.initial_multiplier * self.problem.n_dims)

    def initialize_variables(self):
        if not all(isinstance(b, (FloatVar, IntegerVar)) for b in self.problem.bounds):
            raise ValueError("Surrogate search requires FloatVar or IntegerVar bounds.")
        self.span = self.problem.ub - self.problem.lb
        if np.any(self.span <= 0) or not np.all(np.isfinite(self.span)):
            raise ValueError("Surrogate search requires finite bounds with positive width.")
        self.pop_size = self.parameters["pop_size"] or self._default_size()
        self.max_fe = getattr(self.termination, "max_fe", None)
        if self.max_fe is not None and self.max_fe < self.pop_size:
            raise ValueError("max_fe must cover the initial design. Reduce pop_size or increase max_fe.")
        self.sign = 1 if self.problem.minmax == "min" else -1

    def initialization(self):
        if self.pop is None:
            design = latin_hypercube(self.generator, self.pop_size, self.problem.n_dims)
            self.pop = [self.generate_agent(self._decode(x)) for x in design]
        self.archive = self.pop.copy()

    def _decode(self, point):
        return self.correct_solution(self.problem.lb + self.span * point)

    def _encode(self, solution):
        return (solution - self.problem.lb) / self.span

    def _data(self, agents=None):
        if agents is None:
            agents = self.archive
        points = self._encode(np.array([a.solution for a in agents]))
        values = np.array([self.sign * a.target.fitness for a in agents], dtype=float)
        return points, values

    def _remaining(self):
        return self.max_fe is None or self.nfe_counter < self.max_fe

    def _observe(self, point):
        if not self._remaining():
            return None
        agent = self.generate_agent(self._decode(point))
        self.archive.append(agent)
        return agent

    def _refresh(self):
        self.pop = self.get_sorted_and_trimmed_population(self.archive, self.pop_size, self.problem.minmax)


class Kriging:
    """Gaussian correlation, generalized least-squares trend and predictive error."""

    def __init__(self, points, values, theta=1., optimize=True, linear=True):
        self.center = points.mean(axis=0)
        # Standardize each coordinate by its sample standard deviation.
        self.scale = points.std(axis=0, ddof=1)
        self.scale[self.scale < 1e-12] = 1
        self.x = (points - self.center) / self.scale
        n, d = self.x.shape
        self.linear = linear and n > d + 1
        self.design = self._trend(self.x)
        self.theta = np.broadcast_to(theta, (d,)).copy().astype(float)
        if optimize and np.ptp(values) > 0:
            result = minimize(self._likelihood, np.log(self.theta), args=(values,), jac=True, method="L-BFGS-B",
                              bounds=[(np.log(1e-5), np.log(20.))] * d, options={"maxiter": 20})
            self.theta = np.exp(result.x)
        self._fit(values, self.theta)

    def _trend(self, x):
        intercept = np.ones((len(x), 1))
        return np.hstack((intercept, x)) if self.linear else intercept

    def _correlation(self, x, theta):
        return np.exp(-cdist(x * np.sqrt(theta), self.x * np.sqrt(theta), "sqeuclidean"))

    def _fit(self, values, theta):
        corr = self._correlation(self.x, theta)
        # A small nugget also handles duplicate measurements and projections.
        corr.flat[::len(corr) + 1] += 1e-9
        self.factor = cho_factor(corr, lower=True)
        self.precision_design = cho_solve(self.factor, self.design)
        self.trend_cov = np.linalg.pinv(self.design.T @ self.precision_design)
        self.beta = self.trend_cov @ (self.precision_design.T @ values)
        residual = values - self.design @ self.beta
        self.weights = cho_solve(self.factor, residual)
        self.variance = max(0., residual @ self.weights / len(values))
        return corr

    def _likelihood(self, log_theta, values):
        """Profile likelihood and analytic derivatives with respect to log scales."""
        theta = np.exp(log_theta)
        corr = self._fit(values, theta)
        variance = max(self.variance, 1e-20)
        score = len(values) * np.log(variance) + 2 * np.log(np.diag(self.factor[0])).sum()
        sensitivity = cho_solve(self.factor, np.eye(len(values))) - np.outer(self.weights, self.weights) / variance
        weights = sensitivity * corr
        # Contract pairwise squared differences without allocating an N by N by D tensor.
        gradient = 2 * theta * np.sum(self.x * (weights @ self.x - weights.sum(axis=1)[:, None] * self.x), axis=0)
        return score, gradient

    def predict(self, points, return_std=False):
        x = (np.atleast_2d(points) - self.center) / self.scale
        k = self._correlation(x, self.theta)
        trend = self._trend(x)
        mean = trend @ self.beta + k @ self.weights
        if not return_std:
            return mean
        diff = trend - k @ self.precision_design
        error = 1 - np.sum(k.T * cho_solve(self.factor, k.T), axis=0) + np.sum((diff @ self.trend_cov) * diff, axis=1)
        return mean, np.sqrt(self.variance * np.maximum(error, 0))


class MultiquadricRBF:
    """Multiquadric radial basis interpolant with an affine tail."""

    def __init__(self, x, y):
        self.x = x
        n, d = x.shape
        basis = np.sqrt(1 + cdist(x, x, "sqeuclidean"))
        tail = np.column_stack((np.ones(n), x))
        system = np.block([[basis, tail], [tail.T, np.zeros((d + 1, d + 1))]])
        self.coefficients = np.linalg.lstsq(system, np.r_[y, np.zeros(d + 1)], rcond=None)[0]

    def predict(self, points):
        x = np.atleast_2d(points)
        basis = np.sqrt(1 + cdist(x, self.x, "sqeuclidean"))
        return np.column_stack((basis, np.ones(len(x)), x)) @ self.coefficients
