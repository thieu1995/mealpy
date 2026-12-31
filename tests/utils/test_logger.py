import logging

import numpy as np
import pytest

from mealpy import PSO, FloatVar
from mealpy.utils.logger import Logger


def solve(log_to, log_file=None):
    problem = {"bounds": FloatVar(lb=[-2.] * 2, ub=[2.] * 2), "obj_func": lambda x: np.sum(x ** 2),
               "log_to": log_to, "log_file": log_file}
    PSO.OriginalPSO(epoch=3, pop_size=6).solve(problem)


def count_epochs(path):
    return path.read_text().count("Epoch:")


@pytest.fixture(autouse=True)
def clean_loggers():
    names = ["mealpy.swarm_based.PSO.OriginalPSO", "mealpy.utils.problem.Problem", "mealpy.utils.history.History", "mealpy.test_logger"]

    def clean():
        for logger in map(logging.getLogger, names):
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
                handler.close()

    clean()
    yield
    clean()


@pytest.mark.parametrize("log_to", ["console", None])
def test_log_file_is_written_after_a_run_without_one(tmp_path, log_to):
    solve(log_to)
    solve("file", tmp_path / "run.log")
    assert count_epochs(tmp_path / "run.log") == 3


def test_each_run_writes_to_its_own_log_file(tmp_path):
    first, second = tmp_path / "first.log", tmp_path / "second.log"
    solve("file", first)
    solve("file", second)
    assert (count_epochs(first), count_epochs(second)) == (3, 3)
    solve("file", first)
    solve("console")
    assert (count_epochs(first), count_epochs(second)) == (6, 3)


def test_log_file_is_written_when_the_application_configures_logging(tmp_path):
    root, handler = logging.getLogger(), logging.StreamHandler()
    root.addHandler(handler)
    try:
        solve("file", tmp_path / "run.log")
        assert count_epochs(tmp_path / "run.log") == 3
    finally:
        root.removeHandler(handler)


def test_same_destination_keeps_its_handler_and_handlers_of_the_user_stay(tmp_path):
    logger = logging.getLogger("mealpy.test_logger")
    own = logging.NullHandler()
    logger.addHandler(own)
    for name in ["a.log", "a.log", "b.log"]:
        Logger("file", log_file=tmp_path / name).create_logger(name=logger.name)
        assert len(logger.handlers) == 2 and own in logger.handlers
    first = logger.handlers[:]
    Logger("file", log_file=tmp_path / "b.log").create_logger(name=logger.name)
    assert logger.handlers == first
