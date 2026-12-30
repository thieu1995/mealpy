"""Common API contracts for the five CEC 2020 additions."""

import numpy as np
import pytest

from mealpy import AGSK, COLSHADE, EnMODE, EsCMAgES, FloatVar, J2020, get_optimizer_by_class


CONSTRAINED = [COLSHADE.OriginalCOLSHADE, EnMODE.OriginalEnMODE, EsCMAgES.OriginalEsCMAgES]
ENTRIES = [AGSK.OriginalAGSK, J2020.OriginalJ2020, *CONSTRAINED]


@pytest.mark.parametrize("cls", ENTRIES)
def test_registration_and_parameters(cls):
    assert get_optimizer_by_class(cls.__name__) is cls
    family = "evolutionary_based" if cls == EnMODE.OriginalEnMODE else "sota_based"
    assert cls.__module__.split(".")[1] == family
    assert cls.OPT_INFO.kind == ("original" if cls == EnMODE.OriginalEnMODE else "sota")
    assert cls.OPT_INFO.year == 2020
    model = cls()
    model.set_parameters({"epoch": 3, "pop_size": 25})
    with pytest.raises(ValueError, match="pop_size"):
        model.set_parameters({"pop_size": 3})
    assert model.get_parameters()["pop_size"] == model.pop_size == 25


@pytest.mark.parametrize("cls", ENTRIES)
@pytest.mark.parametrize("direction", ["min", "max"])
def test_budget_bounds_targets_and_reuse(cls, direction, sphere_problem):
    calls = []
    bounds = sphere_problem["bounds"]

    def objective(x):
        assert np.all((x >= bounds.lb) & (x <= bounds.ub))
        calls.append(x.copy())
        return np.sum(x * x)

    sphere_problem.update(obj_func=objective, minmax=direction)
    model = cls(epoch=40, pop_size=17)
    initial = np.random.default_rng(55).uniform(bounds.lb, bounds.ub, (17, 5))
    original = initial.copy()
    options = dict(seed=123, starting_solutions=initial, termination={"max_fe": 91})
    saved = model.get_parameters().copy()
    for mode in ("single", "swarm"):
        calls.clear()
        result = model.solve(sphere_problem, mode=mode, **options)
        assert model.nfe_counter == len(calls) == 91
        np.testing.assert_array_equal(initial, original)
        np.testing.assert_array_equal(calls[:17], original)
        costs = np.sum(np.square(calls), axis=1)
        assert result.target.fitness == pytest.approx((min if direction == "min" else max)(costs))
        assert saved == model.get_parameters()
        for a in model.pop + [result]:
            assert a.target.fitness == pytest.approx(np.sum(a.solution ** 2))
        if mode == "single":
            reference = np.array(calls)
        else:
            np.testing.assert_array_equal(calls, reference)


@pytest.mark.parametrize("cls", ENTRIES)
def test_budget_must_cover_initialization(cls, sphere_problem):
    model = cls(epoch=4, pop_size=16)
    with pytest.raises(ValueError, match="max_fe"):
        model.solve(sphere_problem, termination={"max_fe": 15})
    assert model.nfe_counter == 0
    model.solve(sphere_problem, seed=9, termination={"max_fe": 16})
    assert model.nfe_counter == 16
    assert len(model.pop) == 16


@pytest.mark.parametrize("cls", ENTRIES)
def test_smallest_population_one_dimension(cls):
    size = 8 if cls == J2020.OriginalJ2020 else 4
    problem = dict(bounds=FloatVar(lb=[-2.], ub=[3.]), obj_func=np.sum, log_to=None)
    model = cls(epoch=6, pop_size=size)
    best = model.solve(problem, seed=42)
    assert -2. <= best.target.fitness <= 3.
    assert len(model.pop) == size


@pytest.mark.parametrize("cls", CONSTRAINED)
@pytest.mark.parametrize("mode", ["single", "thread"])
def test_feasible_best_uses_full_constraints_and_original_objective(cls, mode):
    # One initial row is feasible. Higher objective values are all infeasible.
    starts = np.linspace(-1., 1., 15).reshape(-1, 1)
    problem = dict(bounds=FloatVar(lb=[-1.], ub=[1.]), obj_func=np.sum, minmax="max",
                   constraints=lambda x: [-1., x[0]], equality_constraints=lambda x: [x[0]], log_to=None)
    model = cls(epoch=10, pop_size=len(starts))
    best = model.solve(problem, seed=17, mode=mode, n_workers=2, starting_solutions=starts, termination={"max_fe": 53})
    assert model.nfe_counter == 53
    assert best.target.fitness == best.solution[0] == 0.
    np.testing.assert_allclose(best.residuals, [-1., 0., -1e-4])
    assert best.violation == 0.
    assert all(a.violation == 0. for a in model.history.list_global_best)
    for a in model.pop:
        assert a.target.fitness == a.solution[0]
        assert a.violation == pytest.approx(max(0, a.solution[0]) + max(0, abs(a.solution[0]) - model.epsilon))


@pytest.mark.parametrize("cls", CONSTRAINED)
def test_invalid_residuals_and_reset(cls, sphere_problem):
    with pytest.raises(ValueError, match="epsilon"):
        cls(epsilon=np.inf)
    model = cls(epoch=4, pop_size=12)
    sphere_problem["equality_constraints"] = lambda x: np.nan
    with pytest.raises(ValueError, match="finite"):
        model.solve(sphere_problem, seed=12)
    sphere_problem["equality_constraints"] = lambda x: x[0] - 1
    model.solve(sphere_problem, seed=12)
    del sphere_problem["equality_constraints"]
    best = model.solve(sphere_problem, seed=12)
    assert best.residuals.size == 0
    assert best.violation == 0.
