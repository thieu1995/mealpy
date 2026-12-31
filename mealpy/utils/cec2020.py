"""Evaluation budgets, constraint residuals and DE operators used by the CEC 2020 entries."""

import numpy as np
from mealpy.utils.constraints import FeasibilityMixin
from mealpy.utils.real_operators import NumericSearch


class CECSearch(NumericSearch):
    """Use the FE clock when available and the generation clock otherwise."""

    def before_initialization(self, starting_solutions=None):
        self._max_fe = getattr(self.termination, "max_fe", None)
        self._epochs = min(self.epoch, getattr(self.termination, "max_epoch", None) or self.epoch)
        if self._max_fe is not None and self._max_fe < self.pop_size:
            raise ValueError("max_fe must cover the initial pop_size.")
        super().before_initialization(starting_solutions)

    def _progress(self, generations):
        if self._max_fe is not None:
            return min(1., self.nfe_counter / self._max_fe)
        return min(1., generations / self._epochs)

    def _allowance(self, requested):
        if self._max_fe is None:
            return requested
        return min(requested, max(0, self._max_fe - self.nfe_counter))

    def _evaluate(self, positions):
        rows = [self.correct_solution(x) for x in positions[:self._allowance(len(positions))]]
        if self.mode == "single":
            return [self.generate_agent(x) for x in rows]
        return self._evaluate_initial_population([self.generate_empty_agent(x) for x in rows])

    def _cost(self, agent):
        return agent.target.fitness if self.problem.minmax == "min" else -agent.target.fitness


class ConstrainedSearch(FeasibilityMixin, CECSearch):
    """Rank reported results with the final tolerance, even during relaxed selection."""

    def before_initialization(self, starting_solutions=None):
        self._incumbent = None
        self._constraint_counts = None
        super().before_initialization(starting_solutions)

    def _residuals(self, solution):
        g = self._constraints(solution)
        equalities = getattr(self.problem, "equality_constraints", None)
        h = np.empty(0) if equalities is None else np.asarray(equalities(solution), dtype=float).ravel()
        if not np.isfinite(h).all():
            raise ValueError("equality_constraints must return finite residuals.")
        if self._constraint_counts is None:
            self._constraint_counts = (g.size, h.size)
        elif self._constraint_counts != (g.size, h.size):
            raise ValueError("The number of inequality and equality constraints must stay constant.")
        return g, h

    def _finalize_agent(self, agent):
        # Constraint callbacks may return views into shared work arrays.
        g, h = self._residuals(agent.solution)
        agent.g, agent.h = g.copy(), h.copy()
        agent.residuals = np.concatenate((agent.g, np.abs(agent.h) - self.epsilon))
        agent.violation = np.maximum(agent.residuals, 0.).sum()
        key = self.problem.minmax
        if self._incumbent is None or self._key(agent, key) < self._key(self._incumbent, key):
            self._incumbent = agent.copy()
        return agent

    def update_global_best_agent(self, pop, save=True):
        # A relaxed tournament or a population cut may discard a strictly feasible trial.
        ranked, best = super().update_global_best_agent(pop, save)
        best = self.get_better_agent(best, self._incumbent, self.problem.minmax)
        self.history.list_global_best[-1] = best
        return ranked, best


def sample_cauchy(generator, center, lower=0.):
    """Cauchy(center, 0.1) conditioned on exceeding lower, then capped at one."""
    angle = np.arctan((lower - center) / 0.1)
    return np.minimum(1., center + 0.1 * np.tan(generator.uniform(angle, np.pi / 2)))


def lehmer(values, weights):
    """Weighted Lehmer mean, with SHADE's absorbing marker for zero crossover."""
    denominator = weights @ values
    return (weights @ (values ** 2)) / denominator if denominator > 0 else -1.


def binomial(generator, parents, mutants, cr):
    """Binomial crossover with a mandatory donor coordinate in every trial."""
    mask = generator.random(parents.shape) < cr[:, None]
    mask[np.arange(len(parents)), generator.integers(parents.shape[1], size=len(parents))] = True
    return np.where(mask, mutants, parents)


def draw_indices(generator, size, *excluded):
    """Draw one uniform index per row, excluding the specified index arrays."""
    # Present each excluded index as a gap in the range of eligible integers.
    indices = generator.integers(size - len(excluded), size=len(excluded[0]))
    for gap in np.sort(excluded, axis=0):
        indices += indices >= gap
    return indices
