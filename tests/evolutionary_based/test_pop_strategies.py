"""Algebraic invariants of matrix evolution strategies."""

import numpy as np
import pytest
from mealpy import FloatVar, MAES, FMAES, OPOA2010, OPOA2015, SAES
from mealpy.evolutionary_based._strategy import rank_update, chol_update


def problem():
    return dict(bounds=FloatVar(lb=[-10.] * 4, ub=[10.] * 4), minmax="min", obj_func=lambda x: x @ x, log_to=None)


@pytest.mark.parametrize("weight", [0.2, -0.1])
def test_factor_updates(weight):
    factor = np.tril(np.random.default_rng(2).normal(size=(4, 4))) + 3 * np.eye(4)
    d = np.arange(4) / 3
    expected = 0.8 * factor @ factor.T + weight * np.outer(d, d)
    new, inv = rank_update(factor, np.linalg.inv(factor), d, 0.8, weight)
    np.testing.assert_allclose(new @ new.T, expected)
    np.testing.assert_allclose(new @ inv, np.eye(4), atol=1e-14)
    chol = factor * np.sqrt(0.8)
    chol_update(chol, np.sqrt(abs(weight)) * d, np.sign(weight))
    np.testing.assert_allclose(chol, np.linalg.cholesky(expected))


def test_fast_maes_equivalence():
    slow, fast = MAES.OriginalMAES(epoch=12), FMAES.OriginalFMAES(epoch=12)
    for model in (slow, fast):
        model.solve(problem(), seed=42)
    np.testing.assert_allclose(slow.factor, fast.factor, atol=1e-13)
    np.testing.assert_allclose(slow.mean, fast.mean, atol=1e-13)


@pytest.mark.parametrize("cls", [OPOA2010.OriginalOPOA2010, OPOA2015.OriginalOPOA2015, SAES.OriginalSAES])
def test_step_adaptation(cls):
    model = cls(epoch=100)
    model.solve(problem(), seed=8)
    assert 0 < model.step < np.inf and model.step != model.sigma
    if hasattr(model, "factor"):
        assert np.all(np.linalg.eigvalsh(model.factor @ model.factor.T) > 0)
