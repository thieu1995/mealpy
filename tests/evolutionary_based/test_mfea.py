import numpy as np
import pytest
from mealpy import BinaryVar, FloatVar, MFEA, PermutationVar, Problem


@pytest.mark.parametrize("method", [MFEA.OriginalMFEA, MFEA.OriginalMFEAII])
def test_unequal_tasks_and_repeatability(method, sphere_problem):
    tasks = [sphere_problem, Problem(bounds=BinaryVar(2), obj_func=np.sum, minmax="max"),
             dict(bounds=PermutationVar(tuple("abcdefg")), obj_func=lambda x: x[0])]
    model = method(epoch=4, pop_size=8)
    answers = model.solve(tasks, seed=21)
    assert model.nfe_counter == 3 * (8 + 4 * 4)
    assert [len(a.solution) for a in answers] == [5, 2, 7]
    assert answers[0].target.fitness == pytest.approx(sphere_problem["obj_func"](answers[0].solution))
    assert np.all(np.isin(answers[1].solution, [0, 1]))
    np.testing.assert_array_equal(np.sort(answers[2].solution), np.arange(7))
    assert np.all(np.diff(model.task_history, axis=0) * [1, -1, 1] <= 0)
    np.testing.assert_array_equal(model.rmp_matrix, model.rmp_matrix.T)
    assert np.all((model.rmp_matrix >= 0) & (model.rmp_matrix <= 1))
    if method == MFEA.OriginalMFEA:
        assert model.rmp_matrix[0, 1] == 0.3
    history = np.array(model.task_history)
    model.solve(tasks, seed=21)
    np.testing.assert_allclose(model.task_history, history)


def test_separated_tasks_learn_low_transfer():
    model = MFEA.OriginalMFEAII(epoch=1, pop_size=6)
    task = dict(bounds=FloatVar(lb=[0] * 80, ub=[1] * 80), obj_func=np.sum, log_to=None)
    starts = np.array([np.zeros((6, 80)), np.ones((6, 80))])
    model.solve([task, task], starting_solutions=starts, seed=12)
    assert model.rmp_matrix[0, 1] < 0.05
    np.testing.assert_array_equal(model.rmp_matrix.diagonal(), [1., 1.])


def test_mfea_rejects_only_one_task(sphere_problem):
    with pytest.raises(ValueError, match="two problems"):
        MFEA.OriginalMFEA().solve([sphere_problem])


@pytest.mark.parametrize("method", [MFEA.OriginalMFEA, MFEA.OriginalMFEAII])
def test_odd_number_of_parents_keeps_task_quotas(method, sphere_problem):
    evaluations = [0, 0, 0]

    def counter(i):
        def objective(x):
            evaluations[i] += 1
            return x @ x
        return objective

    problems = [dict(sphere_problem, obj_func=counter(i)) for i in range(3)]
    model = method(epoch=4, pop_size=7)
    model.solve(problems, seed=7)
    assert evaluations == [7 + 4 * 3] * 3
    assert model.nfe_counter == sum(evaluations)
