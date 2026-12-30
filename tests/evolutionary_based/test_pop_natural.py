import numpy as np
from mealpy import FloatVar, ENES, ONES, SGES, VKDCMA


def problem():
    return dict(bounds=FloatVar(lb=[-5.] * 3, ub=[5.] * 3), minmax="min", obj_func=lambda x: x @ x, log_to=None)


def test_normal_scores_match_log_density_derivatives():
    model = SGES.OriginalSGES(epoch=1)
    model.solve(problem(), seed=4)
    model.factor = np.array([[1., 0., 0.], [0.4, 0.9, 0.], [0.1, -0.2, 1.2]])
    z = np.array([[0.3, -0.2, 0.6]])
    x = model.mean + model.factor @ z[0]

    def log_density(params):
        factor = np.zeros((3, 3))
        factor[model.indices] = params[3:]
        y = np.linalg.solve(factor, x - params[:3])
        return -np.log(np.diag(factor)).sum() - 0.5 * (y @ y)

    params = np.r_[model.mean, model.factor[model.indices]]
    gradient = [(log_density(params + h) - log_density(params - h)) / 2e-6 for h in 1e-6 * np.eye(len(params))]
    np.testing.assert_allclose(model._scores(z)[0], gradient, atol=1e-8)


def test_exact_natural_gradient_matches_fisher_blocks():
    model = ENES.OriginalENES(epoch=2)
    model.solve(problem(), seed=19)
    z = np.random.default_rng(14).normal(size=(12, 3))
    utilities = np.arange(12) / 11
    scores = model._scores(z)
    precision = np.linalg.inv(model.factor @ model.factor.T)
    expected = np.zeros(scores.shape[1])
    for j in range(-1, 3):
        if j == -1:
            indices = np.arange(3)
            fisher = precision
        else:
            indices = np.flatnonzero(model.indices[1] == j) + 3
            fisher = precision[j:, j:].copy()
            fisher[0, 0] += model.factor[j, j] ** -2
        natural = np.linalg.solve(fisher, scores[:, indices].T).T
        baseline = np.average(utilities, weights=np.sum(natural ** 2, axis=1))
        expected[indices] = (utilities - baseline) @ natural / len(z)
    np.testing.assert_allclose(model._gradient(z, utilities), expected, atol=1e-14)


def test_projection_retains_diagonal_ratios_and_unit_volume():
    model = VKDCMA.OriginalVKDCMA(epoch=1)
    model.solve(problem(), seed=7)
    model.spectrum = np.zeros(1)
    updates = np.random.default_rng(5).normal(size=(2, 3))
    expected = model.scale ** 2 * (0.5 + np.sum(updates ** 2, axis=0))
    model._project(updates, 0.5)
    result = np.exp(model._log_variance())
    np.testing.assert_allclose(result / result[0], expected / expected[0])
    np.testing.assert_allclose(np.prod(model.scale ** 2) * np.prod(1 + model.spectrum), 1.)


def test_regression_recovers_score_coefficients_with_intercept():
    model = ONES.OriginalONES(epoch=1)
    model.solve(problem(), seed=12)
    rng = np.random.default_rng(17)
    z = rng.normal(size=(model.pop_size, model.dim))
    design = model._scores(z)
    coefficients = rng.normal(size=design.shape[1])
    utility = design @ coefficients + 1.4
    np.testing.assert_allclose(model._gradient(z, utility), coefficients, atol=1e-12)
