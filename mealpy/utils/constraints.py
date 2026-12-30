"""Feasibility-first ranking for algorithms that explicitly model inequalities."""

import numpy as np


class FeasibilityMixin:
    """Keep objective values intact while ranking by positive residuals first."""

    def _constraints(self, solution):
        function = getattr(self.problem, "constraints", None)
        if function is None:
            return np.empty(0)
        residuals = np.asarray(function(solution), dtype=float).ravel()
        if not np.all(np.isfinite(residuals)):
            raise ValueError("constraints must return finite residuals.")
        return residuals

    def _finalize_agent(self, agent):
        agent.residuals = self._constraints(agent.solution)
        agent.violation = np.maximum(0, agent.residuals).sum()
        return agent

    @staticmethod
    def _key(agent, minmax):
        cost = agent.target.fitness if minmax == "min" else -agent.target.fitness
        return agent.violation, cost

    def get_sorted_population(self, pop, minmax="min"):
        order = sorted(range(len(pop)), key=lambda i: self._key(pop[i], minmax))
        return [pop[i] for i in order], order

    def get_better_agent(self, agent_x, agent_y, minmax="min", reverse=False):
        select = max if reverse else min
        return select(agent_x, agent_y, key=lambda a: self._key(a, minmax)).copy()

    def after_initialization(self):
        ranked, _ = self.get_sorted_population(self.pop, self.problem.minmax)
        self.g_best, self.g_worst = ranked[0].copy(), ranked[-1].copy()
        self.history.store_initial_best_worst(self.g_best, self.g_worst)
