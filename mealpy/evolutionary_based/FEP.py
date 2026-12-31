"""Fast evolutionary programming with self-adaptive Cauchy mutations."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.agent import Agent
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.real_operators import NumericSearch


class OriginalFEP(NumericSearch, Optimizer):
    """
    Fast Evolutionary Programming (Yao, Liu and Lin, 1999).

    Each individual carries a positive step size per coordinate. Mutation uses
    the parent's step sizes. The child inherits log-normal adaptations of them.
    Survivors win the most comparisons against random opponents in the union.

    Parameters
    ----------
    epoch, pop_size : int
        Number of generations and parents.
    n_bouts : int
        Opponents per individual, capped at twice the population size.

    References
    ----------
    Yao, X., Liu, Y. and Lin, G. (1999). Evolutionary programming made faster.
    IEEE Transactions on Evolutionary Computation, 3, 82–102. doi:10.1109/4235.771163
    """

    OPT_INFO = OptInfo(name="Fast Evolutionary Programming", year=1999, difficulty="easy", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 100, n_bouts: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [2, 10000])
        self.n_bouts = self.validator.check_int("n_bouts", n_bouts, [1, 20000])
        self.set_parameters(["epoch", "pop_size", "n_bouts"])

    def initialize_variables(self):
        self.tau = 1 / np.sqrt(2 * np.sqrt(self.problem.n_dims))
        self.tau_global = 1 / np.sqrt(2 * self.problem.n_dims)

    def generate_empty_agent(self, solution=None):
        agent = super().generate_empty_agent(solution)
        agent.strategy = np.maximum(self.generator.random(self.problem.n_dims), self.EPSILON)
        return agent

    def evolve(self, epoch):
        children = []
        for parent in self.pop:
            step = parent.strategy * self.generator.standard_cauchy(self.problem.n_dims)
            change = self.tau_global * self.generator.normal() + self.tau * self.generator.normal(size=self.problem.n_dims)
            strategy = np.maximum(self.EPSILON, parent.strategy * np.exp(change))
            child = Agent(self.correct_solution(parent.solution + step), strategy=strategy)
            if self.mode == "single":
                child.target = self.get_target(child.solution)
            children.append(child)
        pool = self.pop + self.update_target_for_population(children)
        scores = np.array([a.target.fitness for a in pool])
        if self.problem.minmax == "max":
            scores = -scores
        count = min(self.n_bouts, len(pool))
        wins = [np.count_nonzero(score <= self.generator.choice(scores, count, replace=False)) for score in scores]
        self.pop = [pool[i] for i in np.argsort(-np.asarray(wins), kind="stable")[:self.pop_size]]
