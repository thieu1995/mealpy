import numpy as np
import pytest
from mealpy import LaMCTS, FloatVar


def test_rbf_dual_and_predictions():
    x = np.array([[-1., -1.], [1., 1.], [-1., 1.], [1., -1.]])
    labels = np.array([1, 1, -1, -1])
    cls = LaMCTS.OriginalLaMCTS
    dual, bias = cls._fit_svm(x, labels)
    assert dual.sum() == pytest.approx(0., abs=1e-10)
    assert np.all((labels * dual >= 0) & (labels * dual <= 1))
    np.testing.assert_array_equal(cls._predict(x, (x, dual, bias)), labels > 0)


@pytest.mark.parametrize("flat", [True, False])
def test_leaf_membership_and_degenerate_splits(flat):
    model = LaMCTS.OriginalLaMCTS(epoch=5, pop_size=13, leaf_size=12, training_size=30)
    problem = dict(bounds=FloatVar(lb=[-3.] * 3, ub=[3.] * 3), minmax="min",
                   obj_func=lambda x: 1. if flat else x @ x, log_to=None)
    model.solve(problem, seed=7)
    assert len(model.archive) == len(model.costs) == model.nfe_counter == 78
    # Two compact, well-separated clusters make the expected split unambiguous.
    model.archive = np.repeat([[-2., -2., -2.], [1., 1., 1.]], 39, axis=0)
    if not flat:
        model.costs = np.sum(model.archive ** 2, axis=1)
    leaf, path = model._descend()
    assert bool(path) != flat
    for center, scale, rule, branch in path:
        assert np.all(model._predict((leaf - center) / scale, rule) == branch)
