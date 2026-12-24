#!/usr/bin/env python
# Created by "Thieu" at 07:57, 16/03/2022 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from mealpy import Termination
import pytest


@pytest.mark.parametrize("max_epoch, system_code",
                         [
                             ("FA", 0),
                             ([1, 2], 0),
                             ((0.3, 2), 0),
                             (None, 0),
                         ])
def test_max_epoch(max_epoch, system_code):
    term = {
        "max_epoch": max_epoch,
    }
    with pytest.raises(ValueError) as e:
        Termination(termination=term)
    assert e.type == ValueError


@pytest.mark.parametrize("max_time, system_code",
                         [
                             ("FA", 0),
                             (-1, 0),
                             ([1, 2], 0),
                             ((0.3, 2), 0),
                             (None, 0),
                         ])
def test_max_time(max_time, system_code):
    term = {
        "max_time": max_time
    }
    with pytest.raises(ValueError) as e:
        Termination(termination=term)
    assert e.type == ValueError


@pytest.mark.parametrize("max_fe, system_code",
                         [
                             ("FA", 0),
                             (-1, 0),
                             ([1, 2], 0),
                             ((0.3, 2), 0),
                             (None, 0),
                         ])
def test_max_fe(max_fe, system_code):
    term = {
        "max_fe": max_fe
    }
    with pytest.raises(ValueError) as e:
        Termination(termination=term)
    assert e.type == ValueError


@pytest.mark.parametrize("max_early_stop, system_code",
                         [
                             ("FA", 0),
                             (-1, 0),
                             ([1, 2], 0),
                             ((0.3, 2), 0),
                             (None, 0),
                         ])
def test_max_early_stop(max_early_stop, system_code):
    term = {
        "max_early_stop": max_early_stop
    }
    with pytest.raises(ValueError) as e:
        Termination(termination=term)
    assert e.type == ValueError


def test_termination_dict_is_unpacked():
    term = Termination(termination={"max_epoch": 10, "max_time": 5})
    assert term.max_epoch == 10
    assert term.max_time == 5


def test_termination_dict_values_are_validated():
    # Assert the parameter-specific error: a bare ValueError would also
    # pass if the dict were ignored and every criterion were missing
    with pytest.raises(ValueError, match=r"^'max_epoch' is an integer"):
        Termination(termination={"max_epoch": "FA", "max_fe": 100})


def test_log_arguments_are_kept(tmp_path):
    log_file = tmp_path / "termination.log"
    term = Termination(max_epoch=10, log_to="file", log_file=log_file)
    assert term.log_to == "file"
    assert term.log_file == log_file


def test_explicit_criteria_take_precedence_over_dict():
    term = Termination(max_epoch=3, termination={"max_epoch": 10, "max_fe": 100})
    assert term.max_epoch == 3
    # A criterion supplied only in the dict is retained
    assert term.max_fe == 100


def test_explicit_none_disables_a_criterion_from_the_dict():
    criteria = {"max_epoch": 10, "max_fe": 100}
    term = Termination(max_epoch=None, termination=criteria)
    assert term.max_epoch is None
    assert term.max_fe == 100
    assert criteria == {"max_epoch": 10, "max_fe": 100}


def test_file_logging_writes_to_each_configured_file(tmp_path):
    first_file = tmp_path / "first.log"
    second_file = tmp_path / "second.log"
    first = Termination(max_epoch=10, log_to="file", log_file=str(first_file))
    second = Termination(max_epoch=10, log_to="file", log_file=str(second_file))
    first.logger.warning("message for the first file")
    second.logger.warning("message for the second file")
    for handler in second.logger.handlers:
        handler.flush()
    assert "message for the first file" in first_file.read_text()
    assert "message for the second file" not in first_file.read_text()
    assert "message for the second file" in second_file.read_text()
    assert "message for the first file" not in second_file.read_text()


def test_file_logging_after_default_instance(tmp_path):
    Termination(max_epoch=10)
    log_file = tmp_path / "after-default.log"
    term = Termination(max_epoch=10, log_to="file", log_file=str(log_file))
    term.logger.warning("message after a default instance")
    for handler in term.logger.handlers:
        handler.flush()
    assert "message after a default instance" in log_file.read_text()


def _solve_counting_calls(termination):
    import numpy as np
    from mealpy import PSO, FloatVar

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
    optimizer = PSO.OriginalPSO(epoch=10, pop_size=20)
    optimizer.solve(problem, termination=termination, seed=42)
    return calls


def test_solve_stops_at_explicit_max_epoch_over_dict():
    # 20 initial evaluations + 3 epochs of 20, not 10 epochs
    term = Termination(max_epoch=3, termination={"max_epoch": 10, "max_fe": 100000})
    assert _solve_counting_calls(term) == 80


@pytest.mark.parametrize("as_dict", [True, False])
def test_solve_writes_the_stop_message_to_the_termination_log(tmp_path, as_dict):
    log_file = tmp_path / "termination.log"
    options = {"max_epoch": 3, "log_to": "file", "log_file": log_file}
    termination = options if as_dict else Termination(**options)
    assert _solve_counting_calls(termination) == 80
    assert "Stopping criterion with maximum number of epochs" in log_file.read_text()
