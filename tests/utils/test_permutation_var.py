import numpy as np
import pytest

from mealpy import PermutationVar, Problem


@pytest.mark.parametrize("valid_set, solution",
                         [
                             ((0, 1, 2, 3, 4), [1, 2, 3, 4, 0]),
                             ((-10, -4, 10, 6, -2), [6, -10, -2, 10, -4]),
                             (("a", "b", "c"), ["b", "c", "a"]),
                         ])
def test_decode_is_the_inverse_of_encode(valid_set, solution):
    var = PermutationVar(valid_set=valid_set)
    assert list(var.decode(var.encode(solution))) == solution


def test_generated_permutations_survive_encoding():
    var = PermutationVar(valid_set=tuple(range(6)))
    var.seed = 42
    for _ in range(50):
        solution = var.generate()
        assert np.array_equal(var.decode(var.encode(solution)), solution)


def test_problem_decodes_an_encoded_permutation():
    problem = Problem(bounds=PermutationVar(valid_set=(0, 1, 2, 3), name="route"), obj_func=lambda x: 0.0)
    route = [1, 2, 3, 0]
    encoded = problem.encode_solution([route])
    assert list(problem.decode_solution(encoded)["route"]) == route
