"""Multi-operator differential evolution for constrained problems."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.cec2020 import ConstrainedSearch, binomial, draw_indices, lehmer, sample_cauchy
from mealpy.utils.opt_info import OptInfo


class OriginalEnMODE(ConstrainedSearch, Optimizer):
    """
    Multi-operator Differential Evolution (EnMODE).

    The two current-to-pbest operators differ in access to archived vectors.
    Selection starts with the least violated half of the constraints.
    Reported best agents always account for all inequalities from
    ``constraints(x)`` and equalities from ``equality_constraints(x)``.

    Parameters
    ----------
    epoch, pop_size : int
        Maximum generations and initial population size.
    window : int
        Generation at which selection starts using all constraints.
    epsilon : float
        Absolute tolerance on equality residuals.

    References
    ----------
    Sallam, K. M., Elsayed, S. M., Chakrabortty, R. K. and Ryan, M. J. (2020).
    Multi-operator differential evolution algorithm for solving real-world
    constrained optimization problems. IEEE CEC.
    https://doi.org/10.1109/CEC48606.2020.9185722
    """

    OPT_INFO = OptInfo(name="Multi-operator Differential Evolution for Constrained Optimization", year=2020,
                       difficulty="nightmare", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 200, window: int = 100, epsilon: float = 1e-4, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.window = self.validator.check_int("window", window, [1, 100000])
        self.epsilon = self.validator.check_float("epsilon", epsilon, [0., np.finfo(float).max])
        self.set_parameters(["epoch", "pop_size", "window", "epsilon"])

    def before_main_loop(self):
        self.archive = np.empty((0, self.problem.n_dims))
        self.memory_f = np.full(self.pop_size, 0.5)
        self.memory_cr = np.full(self.pop_size, 0.2)
        self.memory_pos = 0
        self.probabilities = np.full(2, 0.5)
        violations = np.maximum([a.residuals for a in self.pop], 0.)
        self.constraint_order = np.argsort(violations.mean(axis=0), kind="stable")
        self.active = self.constraint_order[:(len(self.constraint_order) + 1) // 2]

    def _violation(self, agent):
        return np.maximum(agent.residuals[self.active], 0.).sum()

    def _repair(self, x, mutant):
        lb, ub = self.problem.lb, self.problem.ub
        edge = np.clip(mutant, lb, ub)
        rule = self.generator.integers(3)
        if rule == 0:
            repaired = (edge + x) / 2
        elif rule == 1:
            repaired = np.clip(2 * edge - mutant, lb, ub)
        else:
            repaired = self.generator.uniform(lb, ub, size=x.shape)
        return np.where(mutant == edge, mutant, repaired)

    def _proposals(self):
        n = len(self.pop)
        rng = self.generator
        slot = rng.integers(self.pop_size, size=n)
        f = sample_cauchy(rng, self.memory_f[slot])
        cr = sample_cauchy(rng, self.memory_cr[slot])
        op = rng.choice(2, size=n, p=self.probabilities)
        x = np.array([a.solution for a in self.pop])
        ranked = np.argsort([self._cost(a) for a in self.pop])
        pbest = rng.choice(ranked[:max(2, int(0.25 * n + 0.5))], size=n)
        rows = np.arange(n)
        first = draw_indices(rng, n, rows)
        second = draw_indices(rng, n, rows, first)
        pool = np.vstack((x, self.archive))
        archived = draw_indices(rng, len(pool), rows, first, second)
        last = np.where(op == 0, archived, second)
        mutant = x + f[:, None] * (x[pbest] - x + x[first] - pool[last])
        trials = self._evaluate(binomial(rng, x, self._repair(x, mutant), cr))
        count = len(trials)
        return trials, op[:count], f[:count], cr[:count]

    def _select(self, trials):
        gains = np.zeros(len(trials))
        feasible = np.zeros(len(trials), dtype=bool)
        retained = []
        for i, child in enumerate(trials):
            parent = self.pop[i]
            old, new = self._violation(parent), self._violation(child)
            improvement = self._cost(parent) - self._cost(child)
            if new < old or (new == old == 0 and improvement > 0):
                self.pop[i] = child
                feasible[i] = new == 0
                gains[i] = (old - new) / old if old > 0 else 0.
                gains[i] += max(0., improvement) / (abs(self._cost(parent)) or 1.)
            else:
                # Archive the surviving parent when the trial fails to improve it.
                retained.append(parent.solution)
        if retained:
            self.archive = np.unique(np.vstack((self.archive, retained)), axis=0)
            if len(self.archive) > 2 * self.pop_size:
                keep = self.generator.choice(len(self.archive), 2 * self.pop_size, replace=False)
                self.archive = self.archive[keep]
        gains[feasible] += gains[~feasible].max(initial=0.)
        return gains

    def _learn(self, op, f, cr, gains, progress):
        total = np.bincount(op, weights=gains, minlength=2)
        credit = total / np.maximum(1, np.bincount(op, minlength=2))
        if progress <= 0.75 and credit.sum() > 0:
            self.probabilities = np.clip(credit / credit.sum(), 0.1, 0.9)
        else:
            self.probabilities.fill(0.5)
        if gains.sum() > 0:
            self.memory_f[self.memory_pos] = lehmer(f, gains)
            self.memory_cr[self.memory_pos] = lehmer(cr, gains)
            self.memory_pos = (self.memory_pos + 1) % self.pop_size

    def evolve(self, epoch):
        if not self._allowance(1):
            return
        if epoch >= self.window:
            self.active = self.constraint_order
        trials, op, f, cr = self._proposals()
        progress = self._progress(epoch)
        self._learn(op, f, cr, self._select(trials), progress)
        size = int(0.5 + self.pop_size - (self.pop_size - 4) * progress)
        self.pop.sort(key=lambda a: (self._violation(a), self._cost(a)))
        del self.pop[size:]
