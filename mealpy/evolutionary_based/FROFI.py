"""Differential evolution with feasibility and objective-based replacement."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.constraints import FeasibilityMixin
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.real_operators import NumericSearch


class OriginalFROFI(FeasibilityMixin, NumericSearch, Optimizer):
    """
    Feasibility Rule with the Incorporation of Objective Function Information.

    Pass a problem with `constraints(x)` returning inequality residuals
    (feasible when all are nonpositive). The returned agent exposes the
    unpenalized objective, residuals and total positive violation. When
    constraints are omitted the whole population is feasible.

    Parameters
    ----------
    epoch, pop_size : int
        Generations and population size. At least four parents are needed.

    References
    ----------
    Wang, Y. et al. (2016). Incorporating objective function information
    into the feasibility rule for constrained evolutionary optimization.
    IEEE Transactions on Cybernetics, 46(12), 2938–2952.
    """

    OPT_INFO = OptInfo(name="Feasibility Rule with Objective Function Information", year=2016, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.set_parameters(["epoch", "pop_size"])

    def _trials(self):
        d = self.problem.n_dims
        x = np.array([a.solution for a in self.pop])
        best = self.get_best_agent(self.pop, self.problem.minmax)[0].solution  # objective only
        trials = []
        for i in range(self.pop_size):
            a, b, c = x[self.sample_indexes_exclude_one(self.generator, self.pop_size, i, 3)]
            step = self.generator.choice([0.6, 0.8, 1.]) * (b - c)
            weight = self.generator.random()
            if self.generator.random() < 0.5:
                trial = x[i] + weight * (a - x[i]) + step
            else:
                cross = self.generator.random(d) < self.generator.choice([0.1, 0.2, 1.])
                cross[self.generator.integers(d)] = True
                trial = np.where(cross, a + weight * (best - a) + step, x[i])
            trials.append(self.generate_empty_agent(self.correct_solution(trial)))
        if self.mode == "single":
            for agent in trials:
                agent.target = self.get_target(agent.solution)
        return [self._finalize_agent(a) for a in self.update_target_for_population(trials)]

    def evolve(self, epoch):
        direction = self.problem.minmax
        archive = []
        for i, trial in enumerate(self._trials()):
            parent = self.pop[i]
            if self._key(trial, direction) < self._key(parent, direction):
                self.pop[i] = trial
            elif trial.is_better_than(parent, direction):
                archive.append(trial)

        # Process objective niches from worst to best. An objective-improving
        # rejected trial can replace the most infeasible member of a niche.
        archive.sort(key=lambda a: a.violation, reverse=True)
        order = sorted(range(self.pop_size), key=lambda i: self.pop[i].target.fitness, reverse=direction == "min")
        groups = min(self.pop_size, max(5, (self.problem.n_dims + 1) // 2))
        for group in np.array_split(order, groups):
            if not archive:
                break
            idx = max(group, key=lambda i: self.pop[i].violation)
            if archive[-1].is_better_than(self.pop[idx], direction):
                self.pop[idx] = archive.pop()

        if all(a.violation > 0 for a in self.pop):
            x = self.pop[self.generator.integers(self.pop_size)].solution.copy()
            k = self.generator.integers(self.problem.n_dims)
            x[k] = self.generator.uniform(self.problem.lb[k], self.problem.ub[k])
            mutant = self.generate_agent(self.correct_solution(x))
            idx = max(range(self.pop_size), key=lambda i: self.pop[i].violation)
            if mutant.is_better_than(self.pop[idx], direction):
                self.pop[idx] = mutant
