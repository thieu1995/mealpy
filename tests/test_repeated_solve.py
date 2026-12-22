"""Regression tests for calling solve() repeatedly on the same optimizer."""

import os

import numpy as np
import pytest

from mealpy import BBO, BeesA, BFO, DBO, DE, FloatVar, ORCA, SHADE, Termination


def sphere(solution):
    return np.sum(solution ** 2)


def make_problem(n_dims):
    return {
        "obj_func": sphere,
        "bounds": FloatVar(lb=[-5.] * n_dims, ub=[5.] * n_dims),
        "log_to": None,
    }


def assert_same_run(reused, fresh):
    assert reused.nfe_counter == fresh.nfe_counter
    np.testing.assert_array_equal(reused.g_best.solution, fresh.g_best.solution)
    np.testing.assert_array_equal(reused.history.list_global_best_fit, fresh.history.list_global_best_fit)
    np.testing.assert_array_equal([a.solution for a in reused.pop], [a.solution for a in fresh.pop])
    np.testing.assert_array_equal([a.target.fitness for a in reused.pop], [a.target.fitness for a in fresh.pop])


@pytest.mark.parametrize("cls", [DE.SAP_DE, BFO.ABFO, DBO.OriginalDBO, BeesA.OriginalBeesA, BeesA.ProbBeesA, ORCA.OriginalOrcaOA])
@pytest.mark.parametrize("mode", ["single", "swarm", "thread"])
def test_second_solve_matches_fresh_optimizer(cls, mode):
    reused = cls(epoch=3, pop_size=24)
    fresh = cls(epoch=3, pop_size=24)
    problem = make_problem(5)
    options = dict(mode=mode, n_workers=2, seed=43)

    reused.solve(problem, **options)
    first_history = reused.history
    reused.solve(problem, **options)
    fresh.solve(problem, **options)

    assert reused.history is not first_history
    assert_same_run(reused, fresh)


@pytest.mark.parametrize("cls", [BFO.ABFO, DBO.OriginalDBO])
@pytest.mark.parametrize("mode", [
    "single",
    pytest.param("process", marks=pytest.mark.skipif((os.cpu_count() or 1) < 3, reason="Two workers require an additional CPU for the parent")),
])
def test_solve_rebuilds_dimension_dependent_state(cls, mode):
    reused = cls(epoch=1, pop_size=24)
    reused.solve(make_problem(3), seed=17, mode=mode, n_workers=2)
    reused.solve(make_problem(5), seed=43, mode=mode, n_workers=2)
    fresh = cls(epoch=1, pop_size=24)
    fresh.solve(make_problem(5), seed=43, mode=mode, n_workers=2)
    assert_same_run(reused, fresh)


def test_abfo_keeps_configured_step_sizes():
    model = BFO.ABFO(epoch=1, pop_size=24, C_s=0.2, C_e=0.002)
    for _ in range(3):
        model.solve(make_problem(5), seed=43)
        assert model.C_s == 0.2 and model.C_e == 0.002


@pytest.mark.parametrize("termination", [None, {"max_epoch": 3}])
def test_l_shade_forgets_previous_evaluation_budget(termination):
    model = SHADE.OriginalL_SHADE(epoch=4, pop_size=30)
    problem = make_problem(5)
    model.solve(problem, seed=43, termination=Termination(max_fe=60))
    assert model.max_nfe == 60

    model.solve(problem, seed=43, termination=termination)
    fresh = SHADE.OriginalL_SHADE(epoch=4, pop_size=30)
    fresh.solve(problem, seed=43, termination=termination)
    assert model.max_nfe is None
    assert_same_run(model, fresh)


@pytest.mark.parametrize("cls", [DE.SAP_DE, BeesA.OriginalBeesA, BeesA.ProbBeesA])
@pytest.mark.parametrize("mode", ["single", "swarm"])
def test_solve_reuses_original_starting_solutions(cls, mode):
    model = cls(epoch=3, pop_size=24)
    problem = make_problem(5)
    starts = np.random.default_rng(42).uniform(-4, 4, (24, 5))
    original = starts.copy()
    model.solve(problem, seed=43, mode=mode, starting_solutions=starts)
    model.solve(problem, seed=43, mode=mode, starting_solutions=starts)
    np.testing.assert_array_equal(starts, original)
    fresh = cls(epoch=3, pop_size=24)
    fresh.solve(problem, seed=43, mode=mode, starting_solutions=original)
    assert_same_run(model, fresh)


@pytest.mark.parametrize("mode", ["single", "swarm"])
def test_solve_clears_workers_after_thread_mode(mode):
    model = BBO.OriginalBBO(epoch=1, pop_size=10)
    problem = make_problem(3)
    model.solve(problem, mode="thread", n_workers=2, seed=17)
    assert model.n_workers == 2
    model.solve(problem, mode=mode, seed=43)
    assert model.mode == mode and model.n_workers is None


@pytest.mark.parametrize("with_seed", [True, False])
def test_solve_preserves_problem_dictionary_and_bounds(with_seed):
    problem = make_problem(3)
    if with_seed:
        problem["seed"] = 17
    problem["bounds"].seed = 19
    original = problem.copy()
    model = BBO.OriginalBBO(epoch=1, pop_size=10)
    for seed in (42, 43):
        model.solve(problem, seed=seed)
        assert problem == original
        assert problem["bounds"].seed == 19
        assert model.problem.seed == model.problem.bounds[0].seed == seed
