import numpy as np
import pytest

from mealpy import BCO, FloatVar


def test_bco_default_constructor():
    assert BCO.OriginalBCO().n_chemotaxis == 1


@pytest.mark.parametrize("value", [0, 5])
def test_bco_rejects_invalid_chemotaxis(value):
    with pytest.raises(ValueError, match="n_chemotaxis"):
        BCO.OriginalBCO(n_chemotaxis=value)


def test_bco_swimming_evaluates_bounded_solution():
    def objective(solution):
        assert -1.0 <= solution[0] <= 1.0
        return solution[0]

    problem = {"bounds": FloatVar(lb=[-1.0], ub=[1.0]), "obj_func": objective, "log_to": None}
    model = BCO.OriginalBCO(epoch=10, pop_size=10, n_chemotaxis=2)
    best = model.solve(problem, seed=0)
    assert best.target.fitness == pytest.approx(objective(best.solution))


@pytest.mark.parametrize("minmax", ["min", "max"])
def test_bco_reproduction_keeps_personal_bests_aligned(monkeypatch, minmax):
    problem = {
        "bounds": FloatVar(lb=[0.0], ub=[10.0]),
        "obj_func": lambda x: x[0],
        "minmax": minmax,
        "log_to": None,
    }
    model = BCO.OriginalBCO(epoch=10, pop_size=6)
    # Keep the initial positions fixed until reproduction sorts and copies the parents.
    monkeypatch.setattr(model, "compare_target", lambda *args: False)
    starts = np.array([[3.0], [1.0], [6.0], [2.0], [5.0], [4.0]])
    model.solve(problem, starting_solutions=starts, seed=42)
    parents = [1, 2, 3] if minmax == "min" else [6, 5, 4]
    assert [agent.target.fitness for agent in model.pop] == parents * 2
    for agent, personal_best in zip(model.pop, model.pop_local):
        np.testing.assert_array_equal(personal_best.solution, agent.solution)
