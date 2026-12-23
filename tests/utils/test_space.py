import numpy as np
import pytest

from mealpy import PSO, Problem
from mealpy.utils.space import TransferBinaryVar, TransferBoolVar


@pytest.mark.parametrize("var_class", [TransferBinaryVar, TransferBoolVar])
def test_transfer_var_keeps_the_requested_lower_bound(var_class):
    var = var_class(n_vars=3, lb=-8.0, ub=8.0)

    assert np.array_equal(var.lb, np.array([-8.0, -8.0, -8.0]))
    assert np.array_equal(var.ub, np.array([8.0, 8.0, 8.0]))


@pytest.mark.parametrize("var_class", [TransferBinaryVar, TransferBoolVar])
def test_transfer_var_keeps_a_custom_lower_bound(var_class):
    var = var_class(n_vars=2, lb=-2.5, ub=3.5)

    assert np.array_equal(var.lb, np.array([-2.5, -2.5]))
    assert np.array_equal(var.ub, np.array([3.5, 3.5]))


@pytest.mark.parametrize("var_class, dtype", [(TransferBinaryVar, int), (TransferBoolVar, bool)])
@pytest.mark.parametrize("tf_func", TransferBinaryVar.SUPPORTED_TF_FUNCS)
def test_transfer_decode_preserves_mask_and_random_stream(var_class, dtype, tf_func):
    var = var_class(n_vars=6, tf_func=tf_func)
    var.seed = 43
    encoded = var.encode([True, False, False, True, False, True])
    for _ in range(3):
        decoded = var.decode(encoded)
        assert decoded.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(decoded, encoded)
        assert not np.shares_memory(decoded, encoded)
    np.testing.assert_array_equal(var.generator.random(6), np.random.default_rng(43).random(6))


@pytest.mark.parametrize("var_class", [TransferBinaryVar, TransferBoolVar])
def test_transfer_correct_before_decoding_continuous_positions(var_class):
    var = var_class(n_vars=5, tf_func="sstf_02", lb=-2.5, ub=3.5)
    var.seed = 43
    position = np.array([-10., -0.5, 0., 0.5, 10.])
    with pytest.raises(ValueError, match="correct"):
        var.decode(position)
    probabilities = var.tf_func(np.clip(position, -2.5, 3.5))
    expected = np.random.default_rng(43).random(5) < probabilities
    mask = var.correct(position)
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(var.decode(mask), expected)


def test_transfer_binary_all_zeros_constraint_is_applied_during_correction():
    var = TransferBinaryVar(n_vars=5, tf_func="vstf_01", all_zeros=False)
    var.seed = 43
    mask = var.correct(np.zeros(5))
    assert mask.sum() == 1
    np.testing.assert_array_equal(var.decode(mask), mask)


@pytest.mark.parametrize("var_class", [TransferBinaryVar, TransferBoolVar])
def test_decoded_best_mask_matches_evaluated_fitness(var_class):
    class SelectionProblem(Problem):
        def obj_func(self, solution):
            mask = self.decode_solution(solution)["mask"]
            return np.dot(mask, 2 ** np.arange(mask.size))

    problem = SelectionProblem(bounds=var_class(n_vars=8, name="mask", tf_func="sstf_02"), minmax="max", log_to=None)
    best = PSO.OriginalPSO(epoch=3, pop_size=10).solve(problem, seed=43)
    for _ in range(10):
        np.testing.assert_array_equal(problem.decode_solution(best.solution)["mask"], best.solution)
        assert problem.obj_func(best.solution) == best.target.fitness
