"""Constrained L-SHADE with adaptive Lévy flights."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.cec2020 import ConstrainedSearch, binomial, draw_indices, lehmer, sample_cauchy
from mealpy.utils.opt_info import OptInfo


class OriginalCOLSHADE(ConstrainedSearch, Optimizer):
    """
    COLSHADE for real-world single-objective constrained optimization.

    Supply inequalities via ``constraints(x)`` and signed equalities via
    ``equality_constraints(x)``. Both callbacks are optional. The returned
    solution uses the final equality tolerance throughout the run.

    Parameters
    ----------
    epoch, pop_size : int
        Generation limit and initial population size. Set pop_size to 18 times
        the number of variables for a dimension-dependent population.
    memory_size : int
        Number of success-history slots per mutation strategy.
    prob_levy : float
        Initial probability of Lévy mutation, between zero and one.
    epsilon : float
        Final absolute equality tolerance, positive.

    References
    ----------
    Gurrola-Ramos, J., Hernández-Aguirre, A. and Dalmau-Cedeño, O. (2020).
    COLSHADE for real-world single-objective constrained optimization problems.
    IEEE CEC. https://doi.org/10.1109/CEC48606.2020.9185583
    """

    OPT_INFO = OptInfo(name="Constrained L-SHADE with Adaptive Lévy Flights", year=2020, difficulty="nightmare", kind="sota")

    def __init__(self, epoch: int = 1000, pop_size: int = 90, memory_size: int = 6,
                 prob_levy: float = 0.5, epsilon: float = 1e-4, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [4, 10000])
        self.memory_size = self.validator.check_int("memory_size", memory_size, [1, 10000])
        self.prob_levy = self.validator.check_float("prob_levy", prob_levy, [0., 1.])
        self.epsilon = self.validator.check_float("epsilon", epsilon, (0., np.finfo(float).max))
        self.set_parameters(["epoch", "pop_size", "memory_size", "prob_levy", "epsilon"])

    def before_main_loop(self):
        self.pop.sort(key=lambda a: self._key(a, self.problem.minmax))
        self.archive = []
        self.memory_f = np.full((2, self.memory_size), 0.5)
        self.memory_cr = np.full_like(self.memory_f, 0.5)
        self.memory_pos = np.zeros(2, dtype=int)
        self.levy_probability = self.prob_levy
        self.tolerance = np.maximum(self.epsilon, np.max([np.abs(a.h) for a in self.pop], axis=0))

    def _tighten(self, epoch):
        if not self.tolerance.size:
            return
        remaining = 0.6 - self._progress(epoch - 1)
        step = len(self.pop) / self._max_fe if self._max_fe else 1 / self._epochs
        if remaining <= step:
            self.tolerance.fill(self.epsilon)
        else:
            # Tighten each equality independently if a member meets its current tolerance.
            met = np.min([np.abs(a.h) for a in self.pop], axis=0) <= self.tolerance
            self.tolerance[met] *= (self.epsilon / self.tolerance[met]) ** (step / remaining)

    def _parameters(self, size):
        rng = self.generator
        strategy = (rng.random(size) < self.levy_probability).astype(int)
        slot = rng.integers(self.memory_size, size=size)
        center = self.memory_cr[strategy, slot]
        cr = np.where(center == -1, 0., np.clip(rng.normal(center, 0.1), 0., 1.))
        threshold = np.sqrt((1 - cr / 2) / size)
        f = sample_cauchy(rng, self.memory_f[strategy, slot], threshold)
        return strategy, f, cr

    def _proposals(self, strategy, f, cr):
        rng = self.generator
        size = len(self.pop)
        x = np.array([a.solution for a in self.pop])
        p = rng.integers(int(np.ceil(0.11 * size)), size=size)
        first = draw_indices(rng, size, np.arange(size))
        second = draw_indices(rng, size + len(self.archive), np.arange(size), first)
        pool = np.vstack((x, self.archive)) if self.archive else x
        delta = x[p] - x
        step = delta + x[first] - pool[second]
        levy = strategy == 1
        # The one-sided stable law of index 1/2 has the representation scale / Z^2.
        z = rng.standard_normal(delta[levy].shape)
        step[levy] = delta[levy] * (0.01 / np.maximum(z ** 2, np.finfo(float).tiny))
        mutant = x + f[:, None] * step
        edge = np.clip(mutant, self.problem.lb, self.problem.ub)
        repaired = np.where(mutant == edge, mutant, edge + 0.1 * rng.random(x.shape) * (x - edge))
        return binomial(rng, x, repaired, cr)

    def _relaxed_violation(self, agent):
        return np.maximum(agent.g, 0.).sum() + np.maximum(np.abs(agent.h) - self.tolerance, 0.).sum()

    def _tournament(self, trials):
        objective, violation = np.zeros((2, len(trials)))
        relaxing = np.any(self.tolerance > self.epsilon)
        for i, child in enumerate(trials):
            parent = self.pop[i]
            # Protect the elite using the final feasibility threshold.
            if i == 0 or not relaxing:
                old, new = parent.violation, child.violation
            else:
                old, new = self._relaxed_violation(parent), self._relaxed_violation(child)
            if new < old:
                violation[i] = old - new
            elif new == old == 0 and self._cost(child) < self._cost(parent):
                objective[i] = self._cost(parent) - self._cost(child)
            elif relaxing and child.violation < parent.violation:
                violation[i] = parent.violation - child.violation
            else:
                continue
            self.archive.append(parent.solution.copy())
            self.pop[i] = child
        for gains in (objective, violation):
            if gains.max() > 0:
                gains /= gains.max()
        return objective + violation

    def _learn(self, strategy, f, cr, gains):
        if not gains.sum():
            return
        for op in (0, 1):
            good = (strategy == op) & (gains > 0)
            if not good.any():
                continue
            slot = self.memory_pos[op]
            self.memory_f[op, slot] = lehmer(f[good], gains[good])
            if self.memory_cr[op, slot] != -1:
                self.memory_cr[op, slot] = lehmer(cr[good], gains[good])
            self.memory_pos[op] = (slot + 1) % self.memory_size
        share = gains[strategy == 1].sum() / gains.sum()
        self.levy_probability = np.clip(0.25 * self.levy_probability + 0.75 * share, 0.001, 0.999)

    def evolve(self, epoch):
        if not self._allowance(1):
            return
        self._tighten(epoch)
        strategy, f, cr = self._parameters(len(self.pop))
        trials = self._evaluate(self._proposals(strategy, f, cr))
        n = len(trials)
        self._learn(strategy[:n], f[:n], cr[:n], self._tournament(trials))
        size = int(0.5 + self.pop_size - (self.pop_size - 4) * self._progress(epoch))
        self.pop.sort(key=lambda a: self._key(a, self.problem.minmax))
        del self.pop[size:]
        limit = int(2.6 * size + 0.5)
        if len(self.archive) > limit:
            keep = self.generator.choice(len(self.archive), limit, replace=False)
            self.archive = [self.archive[i] for i in keep]
