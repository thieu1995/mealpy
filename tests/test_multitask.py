import os

import numpy as np
import pandas as pd
import pytest

from mealpy import BBO, DE, FloatVar, Multitask, Problem, Termination


def sphere(solution):
    return np.sum(solution ** 2)


def constant_one(solution):
    return 1.


def make_problem(n_dims):
    return {
        "name": f"sphere{n_dims}",
        "bounds": FloatVar(lb=[-2.] * n_dims, ub=[2.] * n_dims),
        "obj_func": sphere,
        "log_to": None,
    }


@pytest.mark.parametrize("n_jobs", [None, 1])
def test_multitask_isolates_trials_and_problems(tmp_path, n_jobs):
    trials = []

    class TrackedSAP(DE.SAP_DE):
        def before_main_loop(self):
            trials.append((self, self.problem.name, len(self.pop)))

    template = TrackedSAP(epoch=1, pop_size=12)
    first = make_problem(3)
    first["bounds"].seed = 42
    second = Problem(**make_problem(5), seed=43)
    task = Multitask([template], [first, second], terminations=[Termination(max_epoch=1)])
    task.execute(n_trials=2, n_jobs=n_jobs, save_path=tmp_path)

    assert [(name, size) for _, name, size in trials] == [("sphere3", 12)] * 2 + [("sphere5", 12)] * 2
    assert len({id(model) for model, _, _ in trials}) == 4
    assert len({id(model.termination) for model, _, _ in trials}) == 4
    assert template.pop is None and template.history is None and template.pop_size == 12
    assert "seed" not in first and first["bounds"].seed == 42
    assert second.seed == second.bounds[0].seed == 43


def test_multitask_exports_named_configurations_and_applies_settings(tmp_path):
    trials = []

    class TrackedBBO(BBO.OriginalBBO):
        def before_main_loop(self):
            trials.append((self.get_name(), self.mode, len(self.pop)))

    models = [TrackedBBO(epoch=3, pop_size=8) for _ in range(2)]
    # With equal counts, a flat list of two settings applies per optimizer.
    task = Multitask(models, [make_problem(3), make_problem(5)], modes=["single", "thread"], n_workers=2,
                     terminations=[{"max_epoch": 1}, {"max_epoch": 2}])
    for model, name, size in zip(models, ["small", "large"], [10, 14]):
        model.name = name
        model.set_parameters({"pop_size": size})

    task.execute(n_trials=2, save_path=tmp_path, save_convergence=True)
    assert trials == [("small", "single", 10)] * 4 + [("large", "thread", 14)] * 4
    for name, epochs in [("small", 1), ("large", 2)]:
        best = pd.read_csv(tmp_path / "best_fit" / f"{name}_best_fit.csv")
        assert list(best.columns) == ["sphere3", "sphere5"]
        for problem in best:
            history = pd.read_csv(tmp_path / "convergence" / name / f"{problem}_convergence.csv")
            assert list(history.columns) == ["trial_1", "trial_2"]
            assert history.shape == (epochs, 2)
            np.testing.assert_allclose(best[problem], history.iloc[-1])


@pytest.mark.parametrize("modes, expected", [
    (["single"], [["single"] * 3] * 2),
    (("single", "thread"), [["single"] * 3, ["thread"] * 3]),
    (["single", "swarm", "thread"], [["single", "swarm", "thread"]] * 2),
    (["single", "swarm", "thread", "process", "single", "swarm"], [["single", "swarm", "thread"], ["process", "single", "swarm"]]),
    ([("single", "swarm", "thread"), ("process", "single", "swarm")], [["single", "swarm", "thread"], ["process", "single", "swarm"]]),
])
def test_multitask_maps_modes_and_copies_terminations(modes, expected):
    term = {"max_epoch": 1}
    task = Multitask([BBO.OriginalBBO(), BBO.DevBBO()], [make_problem(n) for n in (2, 3, 4)], modes=modes, terminations=[term])
    assert task.modes == expected
    assert len({id(t) for row in task.terminations for t in row}) == 6
    assert all(t == term and t is not term for row in task.terminations for t in row)


@pytest.mark.parametrize("modes", [[], "single", ["single"] * 4, [["single", "swarm"], ["thread"]]])
def test_multitask_rejects_invalid_shapes(modes):
    with pytest.raises(ValueError, match="modes"):
        Multitask([BBO.OriginalBBO(), BBO.DevBBO()], [make_problem(2), make_problem(3), make_problem(4)], modes=modes)


@pytest.mark.skipif((os.cpu_count() or 1) < 3, reason="Multitask requires one additional CPU for the parent")
def test_multitask_parallel_trials_start_from_clean_configuration(tmp_path):
    model = BBO.OriginalBBO(1, 10)
    model.name = "parallel"
    # A previous solve can leave unpicklable state on the template.
    model.solve(dict(make_problem(3), obj_func=lambda x: np.sum(x)), seed=42)
    previous = model.history
    task = Multitask([model], [make_problem(3)], modes=["swarm"])
    task.execute(n_trials=2, n_jobs=2, save_path=tmp_path, save_convergence=True)

    best = pd.read_csv(tmp_path / "best_fit" / "parallel_best_fit.csv")
    history = pd.read_csv(tmp_path / "convergence" / "parallel" / "sphere3_convergence.csv")
    assert history.shape == (1, 2)
    np.testing.assert_allclose(best["sphere3"], history.iloc[-1])
    assert model.history is previous


@pytest.mark.parametrize("n_jobs", [None, 2])
def test_multitask_keeps_results_of_equal_names(tmp_path, n_jobs):
    problems = [make_problem(2), make_problem(2), Problem(**make_problem(2))]
    for problem in problems[:2]:
        problem["obj_func"] = constant_one if problem is problems[1] else sphere
    models = [DE.OriginalDE(epoch=2, pop_size=8), DE.OriginalDE(epoch=4, pop_size=8), BBO.OriginalBBO(epoch=3, pop_size=8)]
    Multitask(models, problems).execute(n_trials=2, n_jobs=n_jobs, save_path=tmp_path, save_convergence=True)

    names = {"OriginalDE": 2, "OriginalDE_2": 4, "OriginalBBO": 3}
    assert {path.name for path in (tmp_path / "best_fit").iterdir()} == {f"{name}_best_fit.csv" for name in names}
    for name, epochs in names.items():
        best = pd.read_csv(tmp_path / "best_fit" / f"{name}_best_fit.csv")
        assert list(best.columns) == ["sphere2", "sphere2_2", "sphere2_3"]
        assert (best["sphere2_2"] == 1).all() and (best[["sphere2", "sphere2_3"]] != 1).all(axis=None)
        for problem in best:
            history = pd.read_csv(tmp_path / "convergence" / name / f"{problem}_convergence.csv")
            assert history.shape == (epochs, 2)
            np.testing.assert_allclose(best[problem], history.iloc[-1])


def test_multitask_keeps_results_of_unnamed_problems(tmp_path):
    problems = [make_problem(2), make_problem(3)]
    for problem in problems:
        del problem["name"]
    Multitask([DE.OriginalDE(epoch=2, pop_size=8)], problems).execute(n_trials=1, save_path=tmp_path)
    assert list(pd.read_csv(tmp_path / "best_fit" / "OriginalDE_best_fit.csv").columns) == ["P", "P_2"]
