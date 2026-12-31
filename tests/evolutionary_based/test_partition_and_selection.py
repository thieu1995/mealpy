"""Non-revisiting search, adaptive strategy state and constraints."""

import numpy as np
import pytest

from mealpy import BSPGA, FEP, FROFI, BinaryVar, FloatVar


def test_bspga_exhaustion_and_repeated_solve():
    seen = []

    def objective(x):
        assert np.all((x == 0) | (x == 1))
        seen.append(tuple(x))
        return x.sum()

    problem = dict(bounds=BinaryVar(3), obj_func=objective, minmax="max", log_to=None)
    model = BSPGA.OriginalBSPGA(epoch=4, pop_size=8)
    for _ in range(2):
        seen.clear()
        best = model.solve(problem, seed=32)
        assert best.target.fitness == 3
        assert model.nfe_counter == len(set(seen)) == len(seen) == 8


def test_bspga_preserves_supplied_common_prefix():
    seen = []

    def objective(x):
        seen.append(x.copy())
        return x.sum()

    starts = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 0, 1]])
    model = BSPGA.OriginalBSPGA(epoch=3, pop_size=4)
    model.solve(dict(bounds=BinaryVar(4), obj_func=objective, log_to=None), starting_solutions=starts, seed=21)
    np.testing.assert_array_equal(seen[:4], starts)
    assert len({tuple(row) for row in seen}) == len(seen)


def test_bspga_prefix_learning_and_mutation():
    model = BSPGA.OriginalBSPGA(epoch=10, pop_size=7, learning_rate=1, pc=1)
    model.solve(dict(bounds=BinaryVar(9), obj_func=np.sum, log_to=None), seed=23)
    assert len(model.visited) == model.nfe_counter > 7
    assert len(model.pop) == 7


def test_bspga_rejects_impossible_population():
    with pytest.raises(ValueError, match="pop_size"):
        BSPGA.OriginalBSPGA(pop_size=5).solve(dict(bounds=BinaryVar(2), obj_func=np.sum))


@pytest.mark.parametrize("mode", ["single", "swarm", "thread"])
def test_fep_strategy(mode, sphere_problem):
    model = FEP.OriginalFEP(epoch=4, pop_size=4, n_bouts=20)
    model.solve(sphere_problem, mode=mode, seed=9)
    assert model.nfe_counter == 20
    assert np.all(np.array([a.strategy for a in model.pop]) > 0)
    assert model.tau == pytest.approx(1 / np.sqrt(2 * np.sqrt(5)))


@pytest.mark.parametrize("direction,sign", [("min", 1), ("max", -1)])
def test_frofi_feasible_history(direction, sign):
    problem = dict(bounds=FloatVar(lb=[-5], ub=[5]), obj_func=lambda x: sign * x[0],
                   constraints=lambda x: [1 - x[0], x[0] - 3], minmax=direction, log_to=None)
    model = FROFI.OriginalFROFI(epoch=6, pop_size=5)
    best = model.solve(problem, mode="swarm", starting_solutions=np.arange(-2., 3.)[:, None], seed=63)
    assert best.target.fitness == sign
    assert all(a.violation == 0 for a in model.history.list_global_best)


def test_frofi_all_infeasible_uses_extra_mutation(sphere_problem):
    sphere_problem["constraints"] = lambda x: 1.
    model = FROFI.OriginalFROFI(epoch=3, pop_size=4)
    best = model.solve(sphere_problem, seed=41)
    assert best.violation == 1.
    assert model.nfe_counter == 4 + 3 * 5
