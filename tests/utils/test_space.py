from itertools import permutations

import numpy as np
import pytest

from mealpy import PSO, Problem
from mealpy.utils.space import (
    BinaryVar, BoolVar, CategoricalVar, FloatVar, IntegerVar, LabelEncoder,
    PermutationVar, SequenceVar, StringVar, TransferBinaryVar, TransferBoolVar,
)


@pytest.mark.parametrize("var, value", [
    (FloatVar(lb=(-5., 0.), ub=(5., 3.)), [-1.25, 2.5]),
    (IntegerVar(lb=(-5, 0), ub=(5, 3)), [-4, 3]),
    (StringVar(("red", "green")), "green"),
    (CategoricalVar(("auto", 0.5, None)), 0.5),
    (SequenceVar([(1,), (2, 3)], return_type=list), [2, 3]),
    (PermutationVar(("A", "B", "C", "D")), ["C", "A", "D", "B"]),
    (BinaryVar(3), [1, 0, 1]),
    (BoolVar(3), [True, False, True]),
    (TransferBinaryVar(3), [0, 1, 1]),
    (TransferBoolVar(3), [False, True, True]),
])
def test_problem_round_trip_and_repeatable_decode(var, value):
    problem = Problem(bounds=var, seed=43)
    encoded = problem.encode_solution([value])
    original = encoded.copy()
    for _ in range(3):
        decoded = problem.decode_solution(encoded)[var.name]
        np.testing.assert_array_equal(decoded, value)
        np.testing.assert_array_equal(problem.encode_solution([decoded]), original)
    np.testing.assert_array_equal(encoded, original)
    np.testing.assert_array_equal(problem.bounds[0].generator.random(5), np.random.default_rng(43).random(5))

    generated = problem.generate_solution()
    decoded = problem.decode_solution(generated)[var.name]
    np.testing.assert_array_equal(problem.encode_solution([decoded]), generated)


def test_permutation_preserves_every_valid_order_and_repairs_continuous_keys_once():
    var = PermutationVar((-10, -4, 10, 6, -2))
    for order in permutations(var.valid_set):
        encoded = var.encode(order)
        np.testing.assert_array_equal(var.correct(encoded), encoded)
        assert var.decode(encoded) == list(order)

    keys = np.array([0.3, 0.1, 0.4, 0.2, 0.5])
    corrected = var.correct(keys)
    np.testing.assert_array_equal(corrected, [1, 3, 0, 2, 4])
    assert var.decode(keys) == var.decode(corrected) == [-4, 6, -10, -2, 10]
    np.testing.assert_array_equal(var.correct([2, 2, 0, 0, 1]), [2, 3, 4, 0, 1])


def test_permutation_rejects_duplicate_labels():
    with pytest.raises(ValueError, match="unique"):
        PermutationVar((0, 0, 1))


def test_permutation_generation_preserves_mixed_label_types():
    var = PermutationVar((False, 0, "0", 0.0, None))
    var.seed = 43
    order = var.generate()
    encoded = var.encode(order)
    np.testing.assert_array_equal(np.sort(encoded), np.arange(5))
    assert list(map(type, var.decode(encoded))) == list(map(type, order))


def test_label_encoder_distinguishes_numeric_types_and_accepts_numpy_scalars():
    labels = [False, 0, 0.0, True, 1, 1.0, None, "1"]
    encoder = LabelEncoder().fit(labels + labels)
    codes = encoder.transform(labels)
    assert len(set(codes)) == len(labels) == len(encoder.unique_labels)
    assert encoder.transform([np.bool_(False), np.int64(0), np.float64(0), np.str_("1")]) == codes[:3] + codes[-1:]
    decoded = encoder.inverse_transform(codes)
    assert decoded == labels
    assert list(map(type, decoded)) == list(map(type, labels))
    assert encoder.inverse_transform(np.asarray(codes, dtype=float)) == labels
    assert encoder.inverse_transform([-1, 0.5, len(labels)]) == ["unknown"] * 3


@pytest.mark.parametrize("var", [StringVar(("red", "blue", "red")), CategoricalVar((0, False, 0))])
def test_duplicate_labels_use_only_reachable_codes(var):
    assert var.ub[0] == pytest.approx(2 - var.eps)
    assert len(var.valid_sets[0]) == 2
    for index in (0, 1):
        label = var.decode([index])[0]
        assert label != "unknown"
        np.testing.assert_array_equal(var.encode(label), [index])


def test_mixed_labels_and_scalar_inputs():
    var = CategoricalVar(((0, False, 0, 0.0), ("auto", None, "auto")))
    np.testing.assert_allclose(var.ub, np.array([3, 2]) - var.eps)
    for value in (0, False, 0.0):
        number, option = var.decode(var.encode([value, None]))
        assert type(number) is type(value)
        assert option is None
    scalar = CategoricalVar((None, 42, "hello"))
    for value in (None, 42, "hello"):
        assert scalar.decode(scalar.encode(value)) == [value]
    np.testing.assert_array_equal(scalar.encode(np.array(42)), scalar.encode(42))
    with pytest.raises(ValueError, match="Expected"):
        scalar.encode([42, 42])


def test_sequence_set_keys_ignore_order_and_repeated_sequences():
    var = SequenceVar([[3, 5, 1], [1, 3, 5], [2, 4]], return_type=set)
    assert isinstance(var.generate(), set)
    assert var.ub[0] == pytest.approx(2 - var.eps)
    decoded = var.decode(var.encode([5, 3, 1]))[0]
    assert decoded == {1, 3, 5}
    np.testing.assert_array_equal(var.encode(decoded), [0])
    assert var.decode(var.ub) == [{2, 4}]


@pytest.mark.parametrize("return_type", [list, tuple])
def test_ordered_sequence_keys_preserve_order(return_type):
    var = SequenceVar([[1, 2], [2, 1]], return_type=return_type)
    assert isinstance(var.generate(), return_type)
    for idx, value in enumerate(([1, 2], [2, 1])):
        np.testing.assert_array_equal(var.encode(value), [idx])
        assert var.decode([idx]) == [return_type(value)]


def test_mixed_problem_preserves_permutation_and_scalar_labels():
    problem = Problem(bounds=[
        StringVar(("red", "green"), name="color"),
        PermutationVar(("A", "B", "C", "D"), name="order"),
        CategoricalVar((False, 0, None), name="flag"),
        SequenceVar([[3, 5, 1], [2, 4]], return_type=set, name="items"),
    ])
    original = ["green", ["C", "A", "D", "B"], False, {1, 3, 5}]
    encoded = problem.encode_solution(original)
    corrected = problem.correct_solution(encoded)
    np.testing.assert_array_equal(corrected, encoded)
    decoded = problem.decode_solution(corrected)
    assert decoded["flag"] is False
    assert list(decoded.values()) == original
    np.testing.assert_array_equal(problem.encode_solution(list(decoded.values())), encoded)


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


def test_duplicate_bound_names_preserve_explicit_suffixes_and_caller_variables():
    shared = FloatVar(lb=0., ub=10., name="x")
    bounds = [shared, shared, IntegerVar(lb=0, ub=10, name="x_2"), shared]
    problem = Problem(bounds=bounds)
    decoded = problem.decode_solution(np.array([1.5, 2.5, 3., 4.5]))

    assert [bound.name for bound in bounds] == ["x", "x", "x_2", "x"]
    assert [bound.name for bound in problem.bounds] == ["x", "x_3", "x_2", "x_4"]
    assert list(decoded.items()) == [("x", 1.5), ("x_3", 2.5), ("x_2", 3), ("x_4", 4.5)]


@pytest.mark.parametrize("as_iterator", [False, True])
@pytest.mark.parametrize("names", [("x", "x"), ("x", "label")])
def test_decode_solution_with_bounds_preserves_mixed_values_from_iterables(names, as_iterator):
    bounds = [FloatVar(lb=(0., 0.), ub=(10., 10.), name=names[0]), StringVar(("red", "blue"), name=names[1])]
    solution = Problem.encode_solution_with_bounds([[1.5, 2.5], "blue"], bounds)
    provided = iter(bounds) if as_iterator else bounds
    decoded = Problem.decode_solution_with_bounds(solution, provided)

    second = "x_2" if names[1] == "x" else "label"
    assert list(decoded) == ["x", second]
    np.testing.assert_array_equal(decoded["x"], [1.5, 2.5])
    assert decoded[second] == "blue"
    assert [bound.name for bound in bounds] == list(names)


def test_decode_after_bounds_are_renamed_keeps_both_values():
    problem = Problem(bounds=[FloatVar(name="left"), FloatVar(name="right")])
    problem.bounds[1].name = "left"
    assert problem.decode_solution(np.array([1.5, 2.5])) == {"left": 1.5, "left_2": 2.5}


@pytest.mark.parametrize("var_class, lb, ub", [
    (FloatVar, 10., 0.),
    (FloatVar, (0., 10.), (5., 5.)),
    (FloatVar, float("nan"), 1.),
    (FloatVar, 0., float("inf")),
    (FloatVar, (), ()),
    (IntegerVar, 10, 0),
    (IntegerVar, (0, 10), (5, 5)),
    (IntegerVar, float("nan"), 1),
    (IntegerVar, 0, float("inf")),
    (IntegerVar, (), ()),
])
def test_numeric_var_rejects_invalid_bounds(var_class, lb, ub):
    with pytest.raises(ValueError, match="lb or ub"):
        var_class(lb=lb, ub=ub)


def test_numeric_var_allows_equal_bounds():
    np.testing.assert_array_equal(FloatVar(lb=1., ub=1.).decode([5.]), [1.])
    np.testing.assert_array_equal(IntegerVar(lb=3, ub=3).decode([3.]), [3])


@pytest.mark.parametrize("solution", [[0.5], [0.5, 5., 999.], [[0.5, 5.]], 0.5])
def test_decode_and_correct_solution_reject_wrong_length(solution):
    problem = Problem(bounds=[FloatVar(lb=-1., ub=1., name="x"), FloatVar(lb=0., ub=10., name="y")])

    with pytest.raises(ValueError, match="Expected 2 values"):
        problem.decode_solution(solution)
    with pytest.raises(ValueError, match="Expected 2 values"):
        problem.correct_solution(solution)


@pytest.mark.parametrize("solution", [[[0.5]], [[0.5], [5.], [9.]]])
def test_encode_solution_rejects_wrong_number_of_values(solution):
    problem = Problem(bounds=[FloatVar(lb=-1., ub=1., name="x"), FloatVar(lb=0., ub=10., name="y")])

    with pytest.raises(ValueError, match="Expected 2 values"):
        problem.encode_solution(solution)


@pytest.mark.parametrize("values", [
    [[0.2], [0.6, 5.0]], [[0.2, 0.3, 0.4], [6.]], [[[0.2, 0.6]], 5.], [[0.2, 0.6], [5., 6.]],
])
def test_encode_checks_width_before_joining_variables(values):
    problem = Problem(bounds=[FloatVar(lb=(0., 0.), ub=(1., 1.), name="point"), FloatVar(name="weight")])
    with pytest.raises(ValueError, match="point|weight"):
        problem.encode_solution(values)


def test_encode_accepts_scalar_values_and_iterators_of_bounds():
    problem = Problem(bounds=[FloatVar(lb=(0., 0.), ub=(1., 1.), name="point"), FloatVar(name="weight")])
    values = [[0.2, 0.6], 5.]
    encoded = problem.encode_solution_with_bounds(values, iter(problem.bounds))
    np.testing.assert_array_equal(encoded, [0.2, 0.6, 5.])
    decoded = problem.decode_solution(encoded)
    np.testing.assert_array_equal(problem.encode_solution(list(decoded.values())), encoded)
    assert problem.generate_solution_with_bounds(iter(problem.bounds)).shape == (3,)
