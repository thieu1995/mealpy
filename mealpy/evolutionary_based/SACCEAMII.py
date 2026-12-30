"""Surrogate-assisted cooperative coevolution with recursive differential grouping."""

import numpy as np

from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.surrogate import MultiquadricRBF, SurrogateSearch, offspring


class OriginalSACCEAMII(SurrogateSearch, Optimizer):
    """
    Surrogate-Assisted Cooperative Co-Evolutionary Algorithm of Minamo II.

    Recursive differential grouping identifies interactions once. Optimize
    each block using a separate RBF database and a real-coded GA. Evaluate
    promising changes in a common context and test their concatenation.
    Grouping probes and initial block designs also consume evaluations.

    Parameters
    ----------
    epoch, pop_size : int
        Cooperative rounds and number of initial context candidates.
    group_size : int
        Maximum number of separable coordinates per group.
    inner_epoch : int
        Generations of the GA operating on each surrogate.

    References
    ----------
    Blanchard, J., Beauthier, C. and Carletti, T. (2019). A surrogate-assisted
    cooperative co-evolutionary algorithm using recursive differential grouping
    as decomposition strategy. CEC, 689–696. doi:10.1109/CEC.2019.8790114
    """

    OPT_INFO = OptInfo(name="Surrogate-Assisted Cooperative Co-Evolutionary Algorithm of Minamo II",
                       year=2019, difficulty="hard", kind="original")

    def __init__(self, epoch: int = 100, pop_size: int = 4, group_size: int = 50, inner_epoch: int = 100, **kwargs):
        super().__init__(epoch, pop_size, **kwargs)
        self.group_size = self.validator.check_int("group_size", group_size, [1, 10000])
        self.inner_epoch = self.validator.check_int("inner_epoch", inner_epoch, [1, 10000])
        self.set_parameters(["epoch", "pop_size", "group_size", "inner_epoch"])

    def _groups(self):
        d = self.problem.n_dims
        cache = {}
        rounding = (np.sqrt(d) + 2) * np.finfo(float).eps / 2

        def probe(point):
            key = point.tobytes()
            if key not in cache:
                agent = self._observe(point)
                if agent is None:
                    return np.nan
                cache[key] = agent.target.fitness
            return cache[key]

        def interact(block, rest):
            if not rest or not self._remaining():
                return []
            points = np.zeros((4, d))
            points[1::2, block] = 1
            points[2:, rest] = 0.5
            values = np.array([probe(p) for p in points])
            threshold = rounding / (1 - rounding) * np.abs(values).sum()
            if not np.isfinite(values).all() or abs(values @ [1, -1, -1, 1]) <= threshold:
                return []
            if len(rest) == 1:
                return rest
            middle = len(rest) // 2
            return interact(block, rest[:middle]) + interact(block, rest[middle:])

        pending, separate, groups = list(range(d)), [], []
        while pending:
            block = [pending.pop(0)]
            while pending:
                linked = interact(block, pending)
                if not linked:
                    break
                block.extend(linked)
                pending = sorted(set(pending).difference(linked))
            if len(block) == 1:
                separate.extend(block)
            else:
                groups.append(np.array(block))
        self.generator.shuffle(separate)
        groups.extend(np.array(separate[i:i + self.group_size]) for i in range(0, len(separate), self.group_size))
        return groups

    def initialization(self):
        super().initialization()
        self.groups = self._groups()
        self._refresh()
        context = self._encode(self.pop[0].solution)
        self.databases = []
        for group in self.groups:
            samples = [self.pop[0]]
            for _ in range(len(group) + 1):
                if not self._remaining():
                    break
                x = context.copy()
                x[group] = self.generator.random(len(group))
                samples.append(self._observe(x))
            self.databases.append(samples)
        self._combine(context)
        self._refresh()

    def _combine(self, context):
        proposal = context.copy()
        for group, samples in zip(self.groups, self.databases):
            x, y = self._data(samples)
            proposal[group] = x[y.argmin(), group]
        if not np.array_equal(proposal, context):
            self._observe(proposal)

    def _optimize(self, x, y):
        model = MultiquadricRBF(x, y)
        size = 10 * x.shape[1]
        pop = self.generator.random((size, x.shape[1]))
        scores = model.predict(pop)
        for _ in range(self.inner_epoch):
            children = offspring(self.generator, pop, scores)
            combined = np.vstack((pop, children))
            values = np.r_[scores, model.predict(children)]
            selected = values.argsort()[:size]
            pop, scores = combined[selected], values[selected]
        return pop[0]

    def evolve(self, epoch):
        context = self._encode(self.g_best.solution)
        improved = False
        for group, samples in zip(self.groups, self.databases):
            if not self._remaining():
                break
            x, y = self._data(samples)
            proposal = context.copy()
            proposal[group] = self._optimize(x[:, group], y)
            trial = self._observe(proposal)
            samples.append(trial)
            if self.sign * trial.target.fitness < y.min():
                improved = True
        if improved:
            self._combine(context)
        self._refresh()
