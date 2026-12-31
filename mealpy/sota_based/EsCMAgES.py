"""Epsilon-constrained separable CMA-ES with gradient-based repair."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.cec2020 import ConstrainedSearch
from mealpy.utils.opt_info import OptInfo


class OriginalEsCMAgES(ConstrainedSearch, Optimizer):
    """
    Modified covariance matrix adaptation evolution strategy (esCMAgES).

    The search uses a diagonal covariance, progressively tighter ranking,
    periodic damped least-squares repair and restarts. The optional callbacks
    ``constraints(x)`` and ``equality_constraints(x)`` return signed residuals.
    Constraint-only probes during repair are counted separately from objective
    evaluations in ``constraint_evaluations``.

    Parameters
    ----------
    epoch, pop_size : int
        Generation limit and initial offspring count. The competition used
        4 plus the floor of three times the natural logarithm of the dimension.
    sigma : float
        Initial global step size, in (0, 100).
    epsilon : float
        Final absolute equality tolerance.
    relaxation : int
        Generations until relaxed ranking ends after initialization or restart.

    References
    ----------
    Kumar, A., Das, S. and Zelinka, I. (2020). A modified covariance matrix
    adaptation evolution strategy for real-world constrained optimization
    problems. GECCO Companion. https://doi.org/10.1145/3377929.3398185
    """

    OPT_INFO = OptInfo(name="Epsilon-Constrained Separable CMA-ES with Gradient Repair", year=2020,
                       difficulty="nightmare", kind="sota")

    def __init__(self, epoch: int = 1000, pop_size: int = 10, sigma: float = 1.,
                 epsilon: float = 1e-4, relaxation: int = 500, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.sigma = self.validator.check_float("sigma", sigma, (0., 100.))
        self.epsilon = self.validator.check_float("epsilon", epsilon, (0., np.finfo(float).max))
        self.relaxation = self.validator.check_int("relaxation", relaxation, [1, 100000])
        self.set_parameters(["epoch", "pop_size", "sigma", "epsilon", "relaxation"])

    def before_main_loop(self):
        self.restarts = 0
        self.constraint_evaluations = 0
        self._start_strategy()

    def _rank(self, agent):
        return np.maximum(0., agent.residuals - self.tolerance).sum(), self._cost(agent)

    def _start_strategy(self):
        dim = self.problem.n_dims
        self.generation = self.age = 0
        self._restart_pending = False
        self.step_size = self.sigma
        self.covariance = np.ones(dim)
        self.path_sigma = np.zeros(dim)
        self.path_c = np.zeros(dim)
        self.mu = max(1, len(self.pop) // 3)
        weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = weights / weights.sum()
        eff = self.mu_eff = 1. / (self.weights @ self.weights)
        self.cs = (eff + 2) / (dim + eff + 3)
        self.cc = 4. / (dim + 4)
        rank_one = 2 / (eff * (dim + np.sqrt(2)) ** 2)
        rank_mu = (1 - 1 / eff) * min(1., (2 * eff - 1) / ((dim + 2) ** 2 + eff))
        self.cmu = (dim + 2) * (rank_one + rank_mu) / 3

        strict = sorted(self.pop, key=lambda a: self._key(a, self.problem.minmax))
        self._local_best = strict[0].copy()
        self._previous_cost = self._cost(strict[0])
        subset = strict[:int(np.ceil(0.9 * len(strict)))]
        count = max(1, len(strict[0].residuals))
        self.tolerance = self._initial_tolerance = np.median([a.violation for a in subset]) / count
        self._decay = max(3., (-5 - np.log(self.tolerance)) / np.log(0.05)) if self.tolerance else 3.
        parents = sorted(self.pop, key=self._rank)[:self.mu]
        positions = np.array([a.solution for a in parents])
        self.mean = self.weights @ positions if self.restarts else positions.mean(axis=0)

    def _restart(self):
        dim = self.problem.n_dims
        size = len(self.pop)
        if size < 8 * dim:
            size = int(size * (1.5 if dim >= 25 else 1.2))
        self.pop = self.generate_population(self._allowance(size))
        self.restarts += 1
        self._start_strategy()

    def _jacobian(self, x, values):
        # Differentiate only the user constraints. Bound and slack derivatives are exact.
        jac = np.zeros((len(values), len(x)))
        for j in range(len(x)):
            step = np.sqrt(np.finfo(float).eps) * max(1., abs(x[j]))
            if x[j] + step > self.problem.ub[j]:
                step = -step
            probe = x.copy()
            probe[j] = np.clip(x[j] + step, self.problem.lb[j], self.problem.ub[j])
            if probe[j] != x[j]:
                residuals = np.concatenate(self._residuals(probe))
                self.constraint_evaluations += 1
                jac[:, j] = (residuals - values) / (probe[j] - x[j])
        return np.vstack((jac, np.eye(len(x)), np.eye(len(x))))

    def _repair(self, agent, iterations):
        """Damped Gauss-Newton iteration on squared slacks for inequalities and bounds."""
        x = agent.solution.copy()
        lb, ub = self.problem.lb, self.problem.ub
        g, h = agent.g, agent.h
        signs = np.concatenate((np.ones(g.size), np.zeros(h.size), -np.ones(x.size), np.ones(x.size)))
        slack = np.sqrt(np.maximum(0., np.concatenate((-g, np.zeros(h.size), x - lb, ub - x))))
        residual = np.concatenate((g, h, x - lb, x - ub)) + signs * slack ** 2
        damping, failures = 0.01, 0
        jac = None
        for _ in range(iterations):
            if jac is None:
                jac = self._jacobian(x, np.concatenate((g, h)))
            # Eliminate diagonal slack columns before solving the damped normal equations.
            derivative = 2 * signs * slack
            inverse = 1. / (damping + derivative ** 2)
            weighted = jac.T * inverse
            try:
                dx = np.linalg.solve(np.eye(len(x)) + weighted @ jac, weighted @ residual)
            except np.linalg.LinAlgError:
                break
            ds = derivative * inverse * (residual - jac @ dx)
            candidate = np.clip(x - dx, lb, ub)
            new_slack = slack - ds
            new_g, new_h = self._residuals(candidate)
            self.constraint_evaluations += 1
            trial = np.concatenate((new_g, new_h, candidate - lb, candidate - ub)) + signs * new_slack ** 2
            if np.linalg.norm(trial) < np.linalg.norm(residual):
                x, slack, g, h, residual = candidate, new_slack, new_g, new_h, trial
                if failures == 0:
                    damping = max(damping / 10, np.finfo(float).eps)
                failures, jac = 0, None
                if np.all(g <= 0) and np.all(np.abs(h) <= self.epsilon):
                    break
            else:
                damping *= 10
                failures += 1
            if failures > 10 or np.linalg.norm(dx) + np.linalg.norm(ds) < 1e-12 * (1 + np.linalg.norm(x)):
                break
        if np.array_equal(x, agent.solution):
            return agent
        return self.generate_agent(self.correct_solution(x))

    def _adapt(self, offspring):
        dim = self.problem.n_dims
        selected = sorted(offspring, key=self._rank)[:self.mu]
        weights = self.weights[:len(selected)]
        weights = weights / weights.sum()
        steps = (np.array([a.solution for a in selected]) - self.mean) / self.step_size
        direction = weights @ steps
        self.mean += self.step_size * direction
        movement = np.max(np.abs(self.step_size * direction))

        # Reconstruct the effective steps after projection and nonlinear repair.
        z = direction / np.sqrt(self.covariance)
        self.path_sigma = (1 - self.cs) * self.path_sigma + np.sqrt(self.cs * (2 - self.cs) * self.mu_eff) * z
        norm = self.path_sigma @ self.path_sigma / dim
        correction = 1 - (1 - self.cs) ** (2 * self.nfe_counter / len(self.pop))
        active = norm / correction < 2 + 4 / (dim + 1)
        self.path_c = (1 - self.cc) * self.path_c + active * np.sqrt(self.cc * (2 - self.cc) * self.mu_eff) * direction
        self.covariance *= 1 - self.cmu
        self.covariance += self.path_c ** 2 / self.mu_eff + self.cmu * (1 - 1 / self.mu_eff) * (weights @ steps ** 2)
        self.step_size = np.exp(np.clip(np.log(self.step_size) + self.cs * (norm - 1) / 2, np.log(1e-128), np.log(100.)))
        largest = np.max(self.covariance)
        if not np.isfinite(largest) or self.covariance.min() <= largest * 1e-32 or self.step_size * np.sqrt(largest) < 1e-128:
            self.covariance.fill(1.)
        return movement

    def evolve(self, epoch):
        if not self._allowance(1):
            return
        if self._restart_pending:
            self._restart()
            if not self._allowance(1):
                return
        dim = self.problem.n_dims
        z = self.generator.standard_normal((self._allowance(len(self.pop)), dim))
        offspring = self._evaluate(self.mean + self.step_size * np.sqrt(self.covariance) * z)
        repair_time = self.generation % dim == 0
        large = dim >= 20 and self._constraint_counts[1] > 0
        if repair_time:
            for i, child in enumerate(offspring):
                if not self._allowance(1):
                    break
                if child.violation > 0 and (not large or self.generator.random() < 0.2):
                    offspring[i] = self._repair(child, 3000 if large else 4)

        movement = self._adapt(offspring)
        self.pop = offspring
        current = min(offspring, key=lambda a: self._key(a, self.problem.minmax))
        change = abs(self._cost(current) - self._previous_cost)
        self._previous_cost = self._cost(current)
        if self._key(current, self.problem.minmax) <= self._key(self._local_best, self.problem.minmax):
            self._local_best, self.age = current.copy(), 0
        else:
            self.age += 1
        if large and repair_time and self._local_best.violation > 0 and self._allowance(1):
            candidate = self._repair(self._local_best, 5000)
            self._local_best = self.get_better_agent(candidate, self._local_best, self.problem.minmax)
        self._restart_pending = self.generation > self.relaxation and (movement < 1e-25 or change < 1e-25 or self.age > 300)
        self.generation += 1
        self.tolerance = self._initial_tolerance * max(0., 1 - self.generation / self.relaxation) ** self._decay
