"""Two-population self-adaptive differential evolution with crowding."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.cec2020 import CECSearch
from mealpy.utils.opt_info import OptInfo


class OriginalJ2020(CECSearch, Optimizer):
    """
    j2020 for single-objective bound-constrained optimization.

    A generation sweeps the large population once, then spends the same
    number of trials in the small population. The large population uses
    nearest-neighbour competition. Updates are sequential in both groups.

    Parameters
    ----------
    epoch : int
        Maximum number of paired sweeps.
    pop_size : int
        Total size, at least eight. Use 8 times the dimension for the
        competition split of 7D and D (D at least four).

    References
    ----------
    Brest, J., Sepesy Maučec, M. and Bošković, B. (2020). Differential
    evolution algorithm for single objective bound-constrained optimization:
    Algorithm j2020. IEEE CEC. https://doi.org/10.1109/CEC48606.2020.9185551
    """

    OPT_INFO = OptInfo(name="Self-Adaptive Differential Evolution with Crowding (j2020)", year=2020, difficulty="hard", kind="sota")

    def __init__(self, epoch: int = 1000, pop_size: int = 80, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [8, 10000])
        self.set_parameters(["epoch", "pop_size"])
        self.is_parallelizable = False

    def _finalize_agent(self, agent):
        agent.f, agent.cr = 0.5, 0.9
        return agent

    def before_main_loop(self):
        self.small_size = max(4, int(self.pop_size / 8 + 0.5))
        self.big_size = self.pop_size - self.small_size
        self._budget = self._max_fe or self.pop_size + 2 * self.big_size * self._epochs
        self.age = 0
        self.restarts = [0, 0]

    @staticmethod
    def _crowded(group, best):
        equal = sum(abs(a.target.fitness - best.target.fitness) < 1e-12 for a in group)
        return equal > max(2, len(group) / 4)

    def _restart(self, indices, group):
        count = self._allowance(len(indices))
        if count:
            # Evaluate new rows so that every MEALPY agent has a matching target.
            for i, agent in zip(indices, self.generate_population(count)):
                self.pop[i] = agent
            self.restarts[group] += 1

    def _donors(self, index, big):
        if not big:
            selected = self.sample_indexes_exclude_one(self.generator, self.small_size, index - self.big_size, 3)
            return selected + self.big_size
        migrants = min(3, 1 + 3 * self.nfe_counter // self._budget)
        base = self.sample_indexes_exclude_one(self.generator, self.big_size, index, 1)
        pair = self.sample_indexes_exclude_list(self.generator, self.big_size + migrants, [index, base], 2)
        return base, pair[0], pair[1]

    def _trial(self, index, big):
        rng = self.generator
        parent = self.pop[index]
        a, b, c = self._donors(index, big)
        f, cr = parent.f, parent.cr
        if rng.random() < 0.1:
            f = (0.01 if big else 0.17) + 1.1 * rng.random()
        if rng.random() < 0.1:
            cr = rng.random() if big else 0.1 + 0.7 * rng.random()
        donor = self.pop[a].solution + f * (self.pop[b].solution - self.pop[c].solution)
        mask = rng.random(self.problem.n_dims) < cr
        mask[rng.integers(self.problem.n_dims)] = True
        x = np.where(mask, donor, parent.solution)
        lb, ub = self.problem.lb, self.problem.ub
        # Periodic repair keeps points already on either face unchanged.
        width = np.where(ub > lb, ub - lb, 1.)
        x = np.where(x < lb, lb + (x - lb) % width, np.where(x > ub, ub - (ub - x) % width, x))
        trial = self.generate_agent(self.correct_solution(x))
        trial.f, trial.cr = f, cr
        return trial

    def _sweep(self, big):
        best_cost = min(map(self._cost, self.pop))
        if big:
            locations = np.array([a.solution for a in self.pop[:self.big_size]])
        for step in range(self._allowance(self.big_size)):
            index = step if big else self.big_size + step % self.small_size
            trial = self._trial(index, big)
            if big:
                self.age += 1
                distance = locations - trial.solution
                index = int(np.argmin(np.einsum("ij,ij->i", distance, distance)))
            cost = self._cost(trial)
            if cost <= self._cost(self.pop[index]):
                self.pop[index] = trial
                if big:
                    locations[index] = trial.solution
                if cost < best_cost:
                    best_cost, self.age = cost, 0

    def evolve(self, epoch):
        if not self._allowance(1):
            return
        split = self.big_size
        best = min(self.pop, key=self._cost)
        if self.age > self._budget / 10 or self._crowded(self.pop[:split], best):
            self._restart(range(split), 0)
            self.age = 0
        self._sweep(big=True)
        if not self._allowance(1):
            return
        best_big = min(self.pop[:split], key=self._cost)
        elite = min(range(split, self.pop_size), key=lambda i: self._cost(self.pop[i]))
        if self._cost(best_big) < self._cost(self.pop[elite]):
            self.pop[split] = best_big.copy()
        elif self._crowded(self.pop[split:], self.pop[elite]):
            self._restart([i for i in range(split, self.pop_size) if i != elite], 1)
        self._sweep(big=False)
