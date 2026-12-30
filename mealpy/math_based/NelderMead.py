"""Simplex direct search."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.math_based._local import cost, require_real
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.real_operators import NumericSearch


class OriginalNelderMead(NumericSearch, Optimizer):
    """
    Nelder–Mead direct search in a bounded real domain.

    The simplex has n_dims + 1 vertices. Supply that many starting_solutions
    or let the optimizer perturb one random vertex by five percent per axis.
    Each epoch performs reflection, expansion, contraction or shrinkage.

    References
    ----------
    Nelder, J. A. and Mead, R. (1965). A simplex method for function
    minimization. The Computer Journal, 7, 308–313. doi:10.1093/comjnl/7.4.308
    """

    OPT_INFO = OptInfo(name="Nelder-Mead Simplex Method", year=1965, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.set_parameters(["epoch"])
        self.is_parallelizable = False
        self.sort_flag = True

    def initialize_variables(self):
        require_real(self.problem)
        self.pop_size = self.problem.n_dims + 1

    def initialization(self):
        if self.pop is not None:
            return
        base = self.problem.generate_solution()
        self.pop = [self.generate_agent(base)]
        for i, value in enumerate(base):
            x = base.copy()
            delta = 0.05 * (value if value else self.problem.ub[i] - self.problem.lb[i])
            x[i] += delta
            if x[i] > self.problem.ub[i] or x[i] < self.problem.lb[i]:
                x[i] = value - delta
            self.pop.append(self.generate_agent(self.correct_solution(x)))

    def _point(self, position):
        return self.generate_agent(self.correct_solution(position))

    def evolve(self, epoch):
        best, second, worst = self.pop[0], self.pop[-2], self.pop[-1]
        center = np.mean([a.solution for a in self.pop[:-1]], axis=0)
        reflected = self._point(2 * center - worst.solution)
        value = cost(self, reflected)
        if value < cost(self, best):
            expanded = self._point(center + 2 * (center - worst.solution))
            self.pop[-1] = min((expanded, reflected), key=lambda a: cost(self, a))
        elif value < cost(self, second):
            self.pop[-1] = reflected
        else:
            outside = value < cost(self, worst)
            anchor = reflected if outside else worst
            contracted = self._point((center + anchor.solution) / 2)
            if cost(self, contracted) < cost(self, anchor):
                self.pop[-1] = contracted
            else:
                self.pop[1:] = [self._point((best.solution + a.solution) / 2) for a in self.pop[1:]]
