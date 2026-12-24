#!/usr/bin/env python
# --------------------------------------------------%

import numpy as np
import pytest

from mealpy.utils.target import Target


def test_target_weights_length_mismatch_raises():
    # A weights list shorter or longer than the objectives must not be
    # silently replaced by equal weights: that changes the fitness the
    # user asked for without any signal (Problem already raises
    # ValueError for a mismatched `obj_weights` length).
    with pytest.raises(ValueError):
        Target([1.0, 2.0], [10.0])
    with pytest.raises(ValueError):
        Target([1.0, 2.0], [1.0, 2.0, 100.0])


def test_target_default_weights_are_equal_weights():
    target = Target([1.0, 2.0])
    np.testing.assert_array_equal(target.weights, [1.0, 1.0])
    assert target.fitness == 3.0
    # copy() round-trips through the stored weights
    copied = target.copy()
    np.testing.assert_array_equal(copied.weights, [1.0, 1.0])
    assert copied.fitness == target.fitness


def test_target_matching_and_scalar_weights_unchanged():
    target = Target([1.0, 2.0], [0.5, 0.5])
    np.testing.assert_array_equal(target.weights, [0.5, 0.5])
    assert target.fitness == 1.5

    scalar = Target([1.0, 2.0], 2.0)
    np.testing.assert_array_equal(scalar.weights, [2.0, 2.0])
    assert scalar.fitness == 6.0


def test_calculate_fitness_mismatched_weights_raises():
    target = Target([1.0, 2.0], [0.5, 0.5])
    with pytest.raises(ValueError):
        target.calculate_fitness([10.0])
    # fitness is left untouched by the rejected call
    assert target.fitness == 1.5
