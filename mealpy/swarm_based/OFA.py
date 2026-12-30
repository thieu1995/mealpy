"""Optimal foraging algorithm."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.real_operators import NumericSearch


class OriginalOFA(NumericSearch, Optimizer):
    """
    Optimal Foraging Algorithm (Zhu and Zhang, 2017).

    Rank-based recruitment uses the worst forager as the best one's reference.
    The prey-choice test can accept a worse position. Its scale depends on
    the absolute objective values, so shifting the objective changes the search.

    Parameters
    ----------
    epoch, pop_size : int
        Number of foraging rounds and foragers.

    References
    ----------
    Zhu, G. and Zhang, W. (2017). Optimal foraging algorithm for global
    optimization. Applied Soft Computing, 51, 294–313. doi:10.1016/j.asoc.2016.11.047
    """

    OPT_INFO = OptInfo(name="Optimal Foraging Algorithm", year=2017, difficulty="easy", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [2, 10000])
        self.set_parameters(["epoch", "pop_size"])
        self.sort_flag = True

    def evolve(self, epoch):
        budget = getattr(self.termination, "max_fe", None) or (self.epoch + 1) * self.pop_size
        progress = min(1., self.nfe_counter / budget)
        positions = np.array([a.solution for a in self.pop])
        references = [self.pop_size - 1] + [self.generator.integers(i) for i in range(1, self.pop_size)]
        weight = self.generator.random(positions.shape) - self.generator.random(positions.shape)
        candidates = positions + progress * weight * (positions - positions[references])
        children = [self.generate_empty_agent(self.correct_solution(x)) for x in candidates]
        if self.mode == "single":
            for child in children:
                child.target = self.get_target(child.solution)
        children = self.update_target_for_population(children)
        elapsed = np.ceil(self.nfe_counter / self.pop_size)
        sign = 1 if self.problem.minmax == "min" else -1
        for i, child in enumerate(children):
            rate = self.generator.random()
            intake = rate * child.target.fitness / (1 + rate * elapsed)
            if sign * intake < sign * self.pop[i].target.fitness / elapsed:
                self.pop[i] = child
