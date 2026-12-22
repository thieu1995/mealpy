#!/usr/bin/env python
# Created by "Thieu" at 00:15, 15/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from mealpy import BBO, PO, SHADE, Problem, Optimizer, FloatVar, PSO, SLO, Termination
import numpy as np
import pytest


@pytest.fixture(scope="module")  # scope: Call only 1 time at the beginning
def model():
    def objective_function(solution):
        return np.sum(solution ** 2)

    problem = {
        "obj_func": objective_function,
        "bounds": FloatVar(lb=[-10, -15, -4, -2, -8], ub=[10, 15, 12, 8, 20]),
        "minmax": "min",
        "log_to": None,
    }
    model = Optimizer()
    model.problem = Problem(**problem)
    return model


def test_set_parameters_validates_combined_updates_before_replacing_state():
    model = BBO.OriginalBBO(1, 10, p_m=0.2, name="custom")
    model.solve({"obj_func": _sphere, "bounds": FloatVar(), "log_to": None}, seed=42)
    original = model.get_parameters().copy()
    population = model.pop
    for update in ({"epoch": 2, "n_elites": 8}, {"epoch": 2, "unknown": 1}):
        with pytest.raises(ValueError):
            model.set_parameters(update)
        assert model.get_parameters() == original
        assert model.epoch == 1 and model.pop is population

    # Eight elites only become valid together with the larger population.
    model.set_parameters({"n_elites": 8, "pop_size": 20})
    model.set_parameters({"epoch": 2})
    assert model.get_parameters() == {"epoch": 2, "pop_size": 20, "p_m": 0.2, "n_elites": 8}
    assert model.get_name() == "custom"
    assert model.pop is None and model.history is None and model.nfe_counter == 0
    expected = BBO.OriginalBBO(epoch=2, pop_size=20, p_m=0.2, n_elites=8)
    np.testing.assert_array_equal(model.mu, expected.mu)
    np.testing.assert_array_equal(model.mr, expected.mr)


def test_set_parameters_preserves_name_assigned_after_construction():
    model = BBO.OriginalBBO(1, 10, name="original")
    model.name = "experiment"
    model.set_parameters({"pop_size": 12})
    model.set_parameters({"epoch": 2})
    assert model.get_name() == "experiment"
    assert model._new_with_parameters({}).get_name() == "experiment"


def test_set_parameters_preserves_raw_population_size():
    model = PO.OriginalPO(2, 5)
    model.set_parameters({"epoch": 3})
    assert (model.pop_n, model.pop_size) == (5, 25)
    model.set_parameters({"pop_size": 6})
    model.set_parameters({"epoch": 4})
    assert (model.pop_n, model.pop_size) == (6, 36)


@pytest.mark.parametrize("memory_size, expected", [(None, 20), (10, 10)])
def test_set_parameters_preserves_dependent_defaults(memory_size, expected):
    with pytest.warns(FutureWarning, match="OriginalSHADE"):
        model = SHADE.OriginalSHADE(pop_size=10, memory_size=memory_size)
        model.set_parameters({"pop_size": 20})
    assert model.memory_size == expected


def test_generate_agent(model):
    pos = np.array([-1, 0, 2, 1, 0, 3])
    agent = model.generate_agent(pos)
    assert np.all(agent.solution == pos)


def test_correct_solution(model):
    pos = np.array([-15.4, 100, 0.4, -9, 7])
    pos = model.correct_solution(pos)
    out = np.clip(pos, model.problem.lb, model.problem.ub)
    assert np.all(pos == out)


def test_nfe_counter_starts_at_zero():
    assert Optimizer().nfe_counter == 0


def test_nfe_counter_counts_only_current_solve():
    calls = 0

    def sphere(solution):
        nonlocal calls
        calls += 1
        return np.sum(solution ** 2)

    problem = {
        "obj_func": sphere,
        "bounds": FloatVar(lb=(-10.0,) * 5, ub=(10.0,) * 5),
        "log_to": None,
    }
    optimizer = PSO.OriginalPSO(epoch=5, pop_size=20)
    # Reuse the optimizer across runs with and without a stopping criterion.
    runs = [
        (None, 120),
        (None, 120),
        ({"max_epoch": 5}, 120),
        (Termination(max_fe=60), 60),
        (None, 120),
    ]
    for termination, expected in runs:
        calls = 0
        optimizer.solve(problem, termination=termination, seed=42)
        assert optimizer.nfe_counter == calls == expected


def test_get_target(model):
    pos = np.array([1, 2, 0, 2, 1])
    target = model.get_target(pos)
    fit = np.sum(pos ** 2)
    assert target.fitness == fit


def test_create_solution(model):
    pos = np.array([1, 2, 0, 2, 1])
    agent = model.generate_agent()
    assert len(agent.solution) == model.problem.n_dims
    assert len(agent.target.objectives) == model.problem.n_objs
    assert isinstance(pos, np.ndarray)


def test_generate_population(model):
    n_agent = 10
    pop = model.generate_population(pop_size=n_agent)
    idx_rand = np.random.choice(range(0, n_agent))
    agent = pop[idx_rand]
    assert type(pop) is list
    assert len(pop) == n_agent
    assert len(agent.solution) == model.problem.n_dims


def _sphere(solution):
    return np.sum(solution ** 2)


def _population_model(optimizer, mode):
    problem = {
        "obj_func": _sphere,
        "bounds": FloatVar(lb=(-10.0,) * 5, ub=(10.0,) * 5),
        "log_to": None,
    }
    model = optimizer(epoch=1, pop_size=20)
    model.check_problem(problem, seed=1)
    model.mode, model.n_workers = mode, 2
    model.initialize_variables()
    return model


@pytest.mark.parametrize("mode", ["swarm", "thread", "process"])
def test_generate_population_matches_seeded_single_mode(mode):
    model = _population_model(PSO.CL_PSO, mode)
    reference = _population_model(PSO.CL_PSO, "single")
    for size in (20, 5):
        before = model.nfe_counter
        pop = model.generate_population(size)
        expected = reference.generate_population(size)
        assert model.nfe_counter - before == size
        assert len({a.solution.tobytes() for a in pop}) == size
        for agent, original in zip(pop, expected):
            np.testing.assert_array_equal(agent.solution, original.solution)
            np.testing.assert_array_equal(agent.velocity, original.velocity)
            assert agent.target.fitness == pytest.approx(_sphere(agent.solution))
            assert agent.local_target.fitness == agent.target.fitness
            assert agent.local_target is not agent.target


def test_generate_population_counts_extra_evaluations():
    model = _population_model(SLO.ModifiedSLO, "thread")
    pop = model.generate_population()
    assert model.nfe_counter == 2 * len(pop)
    for agent in pop:
        assert agent.target.fitness == pytest.approx(_sphere(agent.solution))
        assert agent.local_target.fitness == pytest.approx(_sphere(agent.local_solution))


@pytest.fixture
def starting_solutions():
    return np.linspace(-9, 9, 100).reshape(20, 5)


@pytest.mark.parametrize("mode", ["single", "swarm", "thread", "process"])
def test_starting_solutions_initialize_personal_bests(mode, starting_solutions):
    model = _population_model(PSO.CL_PSO, mode)
    model.before_initialization(starting_solutions.copy())
    assert model.nfe_counter == len(starting_solutions)
    np.testing.assert_array_equal([agent.solution for agent in model.pop], starting_solutions)
    for agent in model.pop:
        assert agent.local_target.fitness == pytest.approx(_sphere(agent.solution))
        assert agent.local_target is not agent.target


def test_solve_finalizes_starting_solutions_once(starting_solutions):
    model = _population_model(SLO.ModifiedSLO, "thread")
    model.solve(model.problem, mode="thread", n_workers=2, seed=1, starting_solutions=starting_solutions)
    # Each agent needs its initial position, its opposite, and one trial position.
    assert model.nfe_counter == 3 * len(starting_solutions)


def test_starting_solutions_respect_custom_generate_agent(starting_solutions):
    model = _population_model(PSO.OriginalPSO, "swarm")
    model.before_initialization(starting_solutions)
    assert model.nfe_counter == len(starting_solutions)
    for agent in model.pop:
        assert agent.local_target.fitness == agent.target.fitness


def test_update_target_for_population(model):
    pop = model.generate_population(5)
    list_targets = [model.get_target(agent.solution) for agent in pop]
    model.mode = "thread"
    pop = model.update_target_for_population(pop)
    for idx, agent in enumerate(pop):
        assert agent.target is not None
        assert agent.target.fitness == list_targets[idx].fitness


def test_get_better_solution(model):
    pos_a = np.array([1, -1, 0, 3, 2])
    pos_b = np.array([0, 0, 0, 0, 1])
    agent_a = model.generate_agent(pos_a)
    agent_b = model.generate_agent(pos_b)
    minmax = model.problem.minmax
    better = model.get_better_agent(agent_a, agent_b, model.problem.minmax)
    if minmax == "min":
        assert agent_b.target.fitness == better.target.fitness
    else:
        assert agent_a.target.fitness == better.target.fitness


def test_compare_agent(model):
    pos_a = np.array([1, -1, 0, 3, 2])
    pos_b = np.array([0, 0, 0, 0, 1])
    agent_a = model.generate_agent(pos_a)
    agent_b = model.generate_agent(pos_b)
    if model.problem.minmax == "min":
        flag = model.compare_target(agent_a.target, agent_b.target, model.problem.minmax)
        assert flag is False
    else:
        flag = model.compare_target(agent_a.target, agent_b.target, model.problem.minmax)
        assert flag is True
