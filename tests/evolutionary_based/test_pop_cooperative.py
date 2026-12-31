import numpy as np
import pytest
from mealpy import FloatVar, COCMA, COEA, COSYNE, HCC


def problem(calls):
    def objective(x):
        calls.append(x.copy())
        return x @ x + np.sum(np.diff(x) ** 2)

    return dict(bounds=FloatVar(lb=[-5.] * 5, ub=[5.] * 5), minmax="min", obj_func=objective, log_to=None)


@pytest.mark.parametrize("cls,upper", [(COCMA.OriginalCOCMA, 0), (HCC.OriginalHCC, 1)])
def test_cma_blocks(cls, upper):
    calls = []
    model = cls(epoch=4, pop_size=9, block_size=2)
    model.solve(problem(calls), seed=35)
    assert [block.dim for _, block in model.blocks] == [2, 2, 1]
    assert len(calls) == 9 * (1 + 4 * (3 + upper))
    for i, (section, block) in enumerate(model.blocks):
        assert block.age == 4
        assert np.linalg.eigvalsh(block.cov).min() > 0
        start = (1 + upper + i) * 9
        mask = np.ones(5, dtype=bool)
        mask[section] = False
        assert np.all(np.ptp(np.array(calls[start:start + 9])[:, mask], axis=0) == 0)


def test_coordinate_context():
    calls = []
    model = COEA.OriginalCOEA(epoch=2, pop_size=8)
    model.solve(problem(calls), seed=7)
    assert len(calls) == 8 + 2 * 5 * 9
    for i, group in enumerate(np.array(calls[8:]).reshape(-1, 9, 5)):
        np.testing.assert_array_equal(np.flatnonzero(np.ptp(group, axis=0)), [i % 5])


def test_permutation_preserves_marginals():
    model = COSYNE.OriginalCOSYNE(epoch=1)
    model.solve(problem([]), seed=12)
    x = np.arange(100).reshape(20, 5)
    y = model._permute(x)
    np.testing.assert_array_equal(y[0], x[0])
    np.testing.assert_array_equal(np.sort(y, axis=0), x)
    assert np.any(y != x)
