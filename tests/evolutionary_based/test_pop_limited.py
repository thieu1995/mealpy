import numpy as np
import pytest
from mealpy import DDCMA, FloatVar, LMCMAES, LMCMA, RMES
from mealpy.evolutionary_based._limited import LimitedFactor


def problem():
    return dict(bounds=FloatVar(lb=[-10.] * 7, ub=[10.] * 7), minmax="min", obj_func=lambda x: x @ x, log_to=None)


def test_implicit_cholesky_after_path_evictions():
    archive = LimitedFactor(7, 4, 3)
    rng = np.random.default_rng(42)
    for epoch in range(1, 30):
        archive.add(rng.normal(size=7), epoch)
        matrix = np.column_stack([archive.transform(z) for z in np.eye(7)])
        cov = np.eye(7)
        for p in archive.paths[archive.times > 0]:
            cov = (1 - archive.rate) * cov + archive.rate * np.outer(p, p)
        np.testing.assert_allclose(matrix @ matrix.T, cov, atol=1e-14)
        x = rng.normal(size=7)
        np.testing.assert_allclose(archive.inverse(matrix @ x), x, atol=1e-14)


@pytest.mark.parametrize("cls", [LMCMAES.OriginalLMCMAES, LMCMA.OriginalLMCMA, RMES.OriginalRMES])
def test_path_order_and_capacity(cls):
    model = cls(epoch=47, pop_size=9)
    model.solve(problem(), seed=42)
    times = model.factor.times if hasattr(model, "factor") else model.times
    assert 0 < times[0] and np.all(np.diff(times) > 0)
    assert len(times) == getattr(model, "memory", 4 + int(3 * np.log(7)))


def test_decoder_correlation_diagonal():
    model = DDCMA.OriginalDDCMA(epoch=32, pop_size=9)
    model.solve(problem(), seed=42)
    np.testing.assert_allclose(np.diag(model.factor @ model.factor.T), 1.)
    assert np.all(model.scale > 0) and np.ptp(model.scale) > 0
