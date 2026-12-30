"""Common evaluation and selection tools for continuous optimizers."""

import numpy as np
from mealpy.utils.real_operators import NumericSearch
from mealpy.utils.space import FloatVar


class _BudgetReached(Exception):
    """A sequential search exhausted its budget during a generation."""


class ContinuousSearch(NumericSearch):
    """Evaluate bounded real vectors and remember the best point, including intermediate probes."""

    def before_initialization(self, starting_solutions=None):
        if not all(isinstance(b, FloatVar) for b in self.problem.bounds):
            raise ValueError("This optimizer requires FloatVar bounds.")
        self._limit = getattr(self.termination, "max_fe", None)
        if self._limit and self._limit < self.pop_size:
            raise ValueError("max_fe must cover the initial population.")
        self._record = None
        self.dim = self.problem.n_dims
        self.lb, self.ub = self.problem.lb, self.problem.ub
        super().before_initialization(starting_solutions)

    def _cost(self, a):
        return a.target.fitness if self.problem.minmax == "min" else -a.target.fitness

    def _finalize_agent(self, agent):
        if self._record is None or self._cost(agent) < self._cost(self._record):
            self._record = agent.copy()
        return agent

    def _one(self, x):
        if self._limit and self.nfe_counter >= self._limit:
            raise _BudgetReached
        return self.generate_agent(self.correct_solution(x))

    def _batch(self, rows):
        count = len(rows)
        if self._limit:
            rows = rows[:max(0, self._limit - self.nfe_counter)]
        if self.mode == "single":
            result = [self._one(x) for x in rows]
        else:
            agents = [self.generate_empty_agent(self.correct_solution(x)) for x in rows]
            result = self._evaluate_initial_population(agents) if agents else []
        if len(rows) < count:
            raise _BudgetReached
        return result

    def _positions(self, agents=None):
        return np.array([a.solution for a in (self.pop if agents is None else agents)])

    def _rank(self, agents):
        return sorted(agents, key=self._cost)

    def _progress(self, epoch):
        if self._limit:
            return self.nfe_counter / self._limit
        return epoch / min(self.epoch, getattr(self.termination, "max_epoch", None) or self.epoch)

    def evolve(self, epoch):
        try:
            self._step(epoch)
        except _BudgetReached:
            # Keep the last complete generation. Partial evaluations still compete for global best.
            pass

    def update_global_best_agent(self, pop, save=True):
        ranked, best = super().update_global_best_agent(pop, save)
        if self._cost(self._record) < self._cost(best):
            best = self._record.copy()
            self.history.list_global_best[-1] = best
        return ranked, best


def log_weights(count):
    """Normalized positive recombination weights in descending rank order."""
    w = np.log((count + 0.5) / np.arange(1, count + 1))
    return w / w.sum()


def symmetric_root(cov):
    """Positive square root and its inverse, flooring numerical null directions."""
    values, vectors = np.linalg.eigh((cov + cov.T) / 2)
    scale = np.sqrt(np.maximum(values, max(1e-30, values[-1] * 1e-14)))
    return (vectors * scale) @ vectors.T, (vectors / scale) @ vectors.T
