"""Powell Direction Set Method."""

import numpy as np
from scipy.optimize import minimize_scalar
from mealpy.optimizer import Optimizer
from mealpy.utils.continuous import ContinuousSearch
from mealpy.utils.opt_info import OptInfo


class OriginalPowell(ContinuousSearch, Optimizer):
    """
    Powell Direction Set Method (POWELL).

    Minimize along a sequence of feasible lines and replace the direction of largest
    decrease after a successful extrapolation.

    Parameters
    ----------
    epoch : int
        Maximum number of iterations. Default is 1000.
    tol : float
        Absolute line search tolerance. Default is 0.0001.

    References
    ----------
    Powell (1964). https://doi.org/10.1093/comjnl/7.2.155
    """

    OPT_INFO = OptInfo(name="Powell Direction Set Method", year=1964, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, tol: float = 0.0001, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.tol = self.validator.check_float("tol", tol, (0., 1.))
        self.pop_size = 1
        self.is_parallelizable = False
        self.set_parameters(["epoch", "tol"])

    def before_main_loop(self):
        self.directions = np.eye(self.dim)

    def _line(self, base, d):
        mask = d != 0
        if not mask.any():
            return base
        x = base.solution
        a, b = (self.lb[mask] - x[mask]) / d[mask], (self.ub[mask] - x[mask]) / d[mask]
        lo, hi = np.minimum(a, b).max(), np.maximum(a, b).min()
        best = base

        def value(t):
            nonlocal best
            trial = self._one(x + t * d)
            best = min(best, trial, key=self._cost)
            return self._cost(trial)

        if hi > lo:
            minimize_scalar(value, method="bounded", bounds=(lo, hi), options={"xatol": self.tol})
        return best

    def _step(self, epoch):
        start = self.pop[0]
        drops = []
        for d in self.directions:
            parent = self.pop[0]
            self.pop[0] = self._line(parent, d)
            drops.append(self._cost(parent) - self._cost(self.pop[0]))
        end = self.pop[0]
        delta = end.solution - start.solution
        if not delta.any():
            return
        extrapolated = self._one(end.solution + delta)
        a, b, c = map(self._cost, (start, end, extrapolated))
        gain = max(drops)
        if c < a and 2 * (a - 2 * b + c) * (a - b - gain) ** 2 < gain * (a - c) ** 2:
            trial = self._line(end, delta)
            if trial is not end:
                self.directions[np.argmax(drops)] = self.directions[-1]
                self.directions[-1] = trial.solution - end.solution
                self.pop[0] = trial
