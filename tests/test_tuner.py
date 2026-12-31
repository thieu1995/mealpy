#!/usr/bin/env python
# Created by "Thieu" at 11:28, 22/03/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from mealpy import BBO, CEM, COA, CompSO, DE, HO, MDE, PO, PSO, FloatVar, Problem, WOA, Tuner
from mealpy.tuner import ParameterGrid
from mealpy.utils.agent import Agent
from mealpy.utils.history import History
from mealpy.utils.target import Target
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import os
import pytest


@pytest.fixture(scope="module")  # scope: Call only 1 time at the beginning
def model():
    model = WOA.OriginalWOA(epoch=10, pop_size=50)
    return model


@pytest.fixture(scope="module")
def problem():
    def objective_function(solution):
        return np.sum(solution ** 2)

    problem = {
        "obj_func": objective_function,
        "bounds": FloatVar(lb=[-10, -10, -10, -10, -10], ub=[10, 10, 10, 10, 10]),
        "minmax": "min",
        "log_to": None,
    }
    return problem


def test_amend_position(model, problem):
    para_grids = {
        "epoch": [10, 20],
        "pop_size": [50, 100]
    }
    tuner = Tuner(model, para_grids)
    tuner.execute(problem)
    tuner.resolve()


@pytest.mark.parametrize("cls, update", [
    (HO.OriginalHO, {"pop_size": 11}),
    (CompSO.OriginalCompSO, {"pop_size": 11}),
    (MDE.OriginalMDE, {"epoch": 0}),
    (MDE.DevMDE, {"epoch": 0}),
    (CEM.OriginalCEM, {"pop_size": 10}),  # Default n_best=20 exceeds half the new size.
    (PSO.OriginalPSO, {"w": 1.5}),
    (DE.OriginalDE, {"cr": 1.5}),
    (WOA.OriginalWOA, {"unknown": 1}),
])
def test_invalid_updates_fail_before_evaluation(problem, cls, update):
    def unexpected_evaluation(solution):
        pytest.fail("The objective should not run with an invalid configuration")

    model = cls(epoch=1)
    original = model.get_parameters().copy()
    with pytest.raises(ValueError) as direct:
        model.set_parameters(update)
    tuner = Tuner(model, {key: [value] for key, value in update.items()})
    with pytest.raises(ValueError) as tuned:
        tuner.execute(dict(problem, obj_func=unexpected_evaluation), verbose=False)
    assert str(tuned.value) == str(direct.value)
    assert model.get_parameters() == original


@pytest.mark.parametrize("cls", [BBO.OriginalBBO, BBO.DevBBO, COA.OriginalCOA])
def test_tuner_rebuilds_state_for_trials_and_resolve(problem, cls):
    model = cls(epoch=1, pop_size=10, name="custom")
    tuner = Tuner(model, {"pop_size": [20]})
    tuner.execute(problem, n_trials=2, verbose=False)
    assert model.pop_size == 10 and model.pop is None
    assert len(tuner.algorithm.pop) == 20
    trial = tuner.algorithm
    best = tuner.best_algorithm
    assert best.pop_size == 20 and best.get_name() == "custom"
    assert best.pop is None and tuner.algorithm is trial
    tuner.resolve()
    assert tuner.algorithm is not trial
    assert len(tuner.algorithm.pop) == 20
    assert tuner.algorithm.nfe_counter == trial.nfe_counter


def test_tuner_isolates_trials_and_preserves_partial_grid_inputs(problem):
    instances = []

    class TrackedPO(PO.OriginalPO):
        def before_main_loop(self):
            instances.append(self)
            super().before_main_loop()

    model = TrackedPO(1, 5)
    tuner = Tuner(model, {"epoch": [1, 2]})
    tuner.execute(problem, n_trials=2, verbose=False)
    assert [m.epoch for m in instances] == [1, 1, 2, 2]
    assert len({id(m) for m in instances}) == 4
    assert all(m.pop_n == 5 and len(m.pop) == 25 for m in instances)
    assert tuner.best_algorithm.pop_size == 25
    assert model.pop is None


@pytest.mark.skipif((os.cpu_count() or 1) < 3, reason="Tuner requires one additional CPU for the parent")
def test_tuner_parallel_trials_rebuild_state():
    objective = Problem(bounds=FloatVar(lb=[-2.] * 3, ub=[2.] * 3), obj_func=np.sum, minmax="max", log_to=None)
    model = BBO.OriginalBBO(epoch=1, pop_size=10)
    tuner = Tuner(model, {"pop_size": [20]})
    tuner.execute(objective, n_trials=2, n_jobs=2, verbose=False)
    assert len(tuner.df_loss) == 2
    assert len(tuner.best_algorithm.mu) == 20
    assert model.pop_size == 10


def test_tuner_n_jobs_one_runs_sequentially():
    # n_jobs=1 is documented to execute sequentially, like MultiTask.
    objective = Problem(bounds=FloatVar(lb=[-2.] * 3, ub=[2.] * 3), obj_func=np.sum, minmax="max", log_to=None)
    model = BBO.OriginalBBO(epoch=1, pop_size=10)
    tuner = Tuner(model, {"pop_size": [20]})
    tuner.execute(objective, n_trials=2, n_jobs=1, verbose=False)
    assert len(tuner.df_loss) == 2
    assert model.pop_size == 10


@pytest.mark.parametrize("minmax, sign", [("min", 1), ("max", -1)])
def test_tuner_best_params_follow_minmax(problem, monkeypatch, minmax, sign):
    # Epochs 2 and 3 share the best mean, and epoch 3 has the smaller spread.
    scores = {1: (9., 11.), 2: (1., 7.), 3: (3., 5.)}

    def solve(self, *args, **kwargs):
        self.history = History()
        return Agent(target=Target(sign * next(trials[self.epoch])))

    trials = {epoch: iter(values) for epoch, values in scores.items()}
    monkeypatch.setattr(WOA.OriginalWOA, "solve", solve)
    tuner = Tuner(WOA.OriginalWOA(epoch=1, pop_size=10), {"epoch": [1, 2, 3]})
    tuner.execute(dict(problem, minmax=minmax), n_trials=2, verbose=False)
    assert tuner.best_params == {"epoch": 3}
    assert tuner.best_score == sign * 4.
    assert tuner.best_algorithm.epoch == 3


@pytest.mark.parametrize("minmax, n_dims", [("min", 5), ("max", 1)])
def test_export_figures_with_one_parameter(tmp_path, monkeypatch, minmax, n_dims):
    charts = []

    def savefig(path, **kwargs):
        ax = plt.gca()
        charts.append((Path(path).relative_to(tmp_path).as_posix(),
                       [text.get_text() for text in ax.get_legend().get_texts()],
                       [line.get_ydata().tolist() for line in ax.get_lines()]))

    monkeypatch.setattr(plt, "savefig", savefig)
    problem = {"obj_func": np.sum, "bounds": FloatVar(lb=[-10.] * n_dims, ub=[10.] * n_dims), "minmax": minmax, "log_to": None}
    tuner = Tuner(WOA.OriginalWOA(epoch=3, pop_size=10), {"pop_size": [10, 20]})
    tuner.execute(problem, n_trials=2, verbose=False)
    tuner.export_figures(save_path=str(tmp_path), exts=(".png",))
    legends = ["pop_size = 10", "pop_size = 20"]
    assert charts == [
        (f"trial{trial}/pop_size.png", legends, tuner.df_loss.loc[tuner.df_loss["trial"] == trial, [1, 2, 3]].values.tolist())
        for trial in (0, 1)
    ]


@pytest.mark.parametrize("para_grids",
                         [
                             ({"epoch": [10, 20], "pop_size": [50, 100]}),
                             ({"epoch": (10,), "pop_size": (50,)}),
                             ({"epoch": 10, "pop_size": 50}),
                         ])
def test_para_grids(problem, para_grids, request):
    def objective_function(solution):
        return np.sum(solution ** 2)

    problem = {
        "obj_func": objective_function,
        "bounds": FloatVar(lb=[-10, -15, -4, -2, -8], ub=[10, 15, 12, 8, 20]),
        "minmax": "min",
        "log_to": None,
    }
    model = WOA.OriginalWOA(epoch=10, pop_size=50)
    try:
        tuner = Tuner(model, para_grids)
        tuner.execute(problem)
        best = tuner.resolve()
        assert isinstance(best.solution, np.ndarray)
    except TypeError:
        assert True


@pytest.mark.parametrize("param_grid", [
    [],
    {},
    {"epoch": [10, 20], "pop_size": [50, 100, 150]},
    {"epoch": [10], "pop_size": np.array([50, 100]), "a": ["x", "y", "z"]},
    [{"epoch": [10, 20], "pop_size": [50, 100]}, {}, {"a": [1, 2, 3], "b": [True, False]}],
    [{}, {"a": [1, 2]}, {}],
])
def test_parameter_grid_getitem_matches_iteration(param_grid):
    grid = ParameterGrid(param_grid)
    expected = list(grid)
    assert len(grid) == len(expected)
    for idx in range(-len(grid), len(grid)):
        assert list(grid[idx].items()) == list(expected[idx].items())
    with pytest.raises(IndexError):
        grid[-len(grid) - 1]
    with pytest.raises(IndexError):
        grid[len(grid)]
