"""Steepest descent with backtracking."""

from mealpy.optimizer import Optimizer
from mealpy.math_based._local import Backtracking
from mealpy.utils.opt_info import OptInfo


class OriginalSD(Backtracking, Optimizer):
    """
    Steepest descent (Cauchy, 1847) with Armijo backtracking.

    Use one real starting point. Each epoch follows the negative gradient.
    The step is multiplied by beta until it meets the sufficient-decrease
    test with coefficient sigma. Provide gradient(x) or use finite differences.

    References
    ----------
    Cauchy, A.-L. (1847). Méthode générale pour la résolution des systèmes
    d'équations simultanées. Comptes Rendus, 25, 536–538.
    """

    OPT_INFO = OptInfo(name="Steepest Descent", year=1847, difficulty="easy", kind="original")
