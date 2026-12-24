#!/usr/bin/env python
# Created by "Thieu" at 07:57, 16/03/2022 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import pytest
from mealpy.utils.fuzzy import FuzzySystem


def test_fuzzify_iterations_endpoints():
    # "low" and "high" are shoulder triangles peaking at 0 and 1, so the
    # memberships must not all collapse to zero at the endpoints.
    fs = FuzzySystem("increase")
    assert fs.fuzzify_iterations(0) == {"low": 1, "medium": 0, "high": 0}
    assert fs.fuzzify_iterations(1) == {"low": 0, "medium": 0, "high": 1}


def test_fuzzify_iterations_interior_unchanged():
    fs = FuzzySystem("increase")
    assert fs.fuzzify_iterations(0.25) == {"low": 0.5, "medium": 0.5, "high": 0}
    assert fs.fuzzify_iterations(0.5) == {"low": 0, "medium": 1, "high": 0}
    assert fs.fuzzify_iterations(0.75) == {"low": 0, "medium": 0.5, "high": 0.5}


@pytest.mark.parametrize("pyramid_type", ["increase", "decrease"])
def test_fuzzy_weights_at_final_iteration(pyramid_type):
    # FuzzyGWO calls get_fuzzy_weights(epoch, epoch) on its last epoch;
    # the weights should continue the trend instead of falling back to
    # the 50/50/50 default used when every membership is zero.
    fs = FuzzySystem(pyramid_type)
    weights = fs.get_fuzzy_weights(100, 100)
    assert weights != (50, 50, 50)
    near_end = fs.get_fuzzy_weights(99, 100)
    for weight, expected in zip(weights, near_end):
        assert weight == pytest.approx(expected, abs=1.0)
