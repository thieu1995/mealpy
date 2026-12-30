"""Check variation, replacement, offspring counts and degenerate parents."""

import numpy as np
import pytest

from mealpy import ASGA, CoDE, G3PCX, GENITOR, GL25, LEP, TDE


@pytest.mark.parametrize("cls, offspring", [
    (CoDE.OriginalCoDE, 27), (TDE.OriginalTDE, 9), (LEP.OriginalLEP, 9), (GENITOR.OriginalGENITOR, 1),
    (G3PCX.OriginalG3PCX, 2), (GL25.OriginalGL25, 1), (ASGA.OriginalASGA, 9),
])
def test_degenerate_parents(cls, offspring, sphere_problem):
    model = cls(epoch=3, pop_size=9)
    result = model.solve(sphere_problem, seed=7, starting_solutions=np.zeros((9, 5)))
    assert result.target.fitness == 0.
    assert model.nfe_counter == 9 + 3 * offspring
    if cls is LEP.OriginalLEP:
        assert all((a.scale > 0).all() and 0 <= a.wins <= 10 for a in model.pop)
    if cls is ASGA.OriginalASGA:
        np.testing.assert_allclose(model.active.T @ model.active, np.eye(1))


def test_trigonometric_zero_cost(sphere_problem):
    with pytest.raises(ValueError):
        CoDE.OriginalCoDE(pop_size=5)
    model = TDE.OriginalTDE(epoch=1, pop_size=4, tm=1, cr=1)
    starts = np.arange(4)[:, None] * np.ones((4, 5))
    sphere_problem.update(obj_func=lambda x: 0.)
    model.solve(sphere_problem, starting_solutions=starts, seed=7)
    np.testing.assert_allclose(model._positions(), (starts.sum(axis=0) - starts) / 3)
