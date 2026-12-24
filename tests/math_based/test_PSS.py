#!/usr/bin/env python
# Created by "Thieu" at 18:17, 19/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from mealpy import PSS
import numpy as np
import pytest


@pytest.mark.parametrize("sampling_method", ["LHS", "MC"])
def test_seed_reproduces_pss_runs_independently_of_global_rng(sphere_problem, sampling_method):
    def make_model():
        return PSS.OriginalPSS(epoch=4, pop_size=16, sampling_method=sampling_method)

    def run(model, seed):
        best = model.solve(sphere_problem, seed=seed)
        return best.solution, model.history.list_global_best_fit, np.array([a.solution for a in model.pop])

    state = np.random.get_state()
    try:
        model = make_model()
        np.random.seed(123)
        expected = run(model, seed=0)
        assert np.random.random() == np.random.RandomState(123).random_sample()
        np.random.seed(456)
        for actual in (run(model, seed=0), run(make_model(), seed=0)):
            for left, right in zip(expected, actual):
                np.testing.assert_array_equal(left, right)
        assert not np.array_equal(expected[2], run(model, seed=1)[2])
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("sampling_method", ["LHS", "MC"])
def test_sampling_advances_between_batches(sphere_problem, sampling_method):
    model = PSS.OriginalPSS(epoch=2, pop_size=16, sampling_method=sampling_method)
    model.check_problem(sphere_problem, seed=42)
    model.initialize_variables()
    first = model.create_population(11)
    second = model.create_population(11)
    assert model.create_population().shape == (model.pop_size, model.problem.n_dims)
    assert first.shape == second.shape == (11, model.problem.n_dims)
    assert not np.array_equal(first, second)
    for batch in (first, second):
        assert np.all((0 <= batch) & (batch < 1))
        if sampling_method == "LHS":
            # Every column must sample each stratum exactly once.
            strata = np.sort((batch * len(batch)).astype(int), axis=0)
            np.testing.assert_array_equal(strata, np.broadcast_to(np.arange(len(batch))[:, None], batch.shape))
