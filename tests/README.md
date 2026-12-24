# MEALPY developer tests

Maintainers and contributors use this directory to verify MEALPY with pytest. For usage examples, see [`examples/`](../examples/).

Run these commands from the repository root.

```bash
python -m pip install -e ".[dev]"
python -m pytest --doctest-modules tests/
python -m flake8 tests/
```

- `test_optimizer_smoke.py` runs optimizer variants on a small Sphere problem. To add a smoke test, add an `optimizer_case(...)` entry under its algorithm family. Pytest reports each variant by name.
- The algorithm-family directories hold tests for specific behavior, validation, and regressions. Use a focused test there when a generic run cannot catch the bug.
- Top-level tests cover framework behavior such as `Optimizer`, `Tuner`, and `Multitask`. `utils/` covers supporting types, including variables, agents, targets, and termination.
- Reuse the `sphere_problem` fixture in `conftest.py` when its bounds fit the test. Give stochastic tests an explicit seed and check the behavior that matters to the regression.

Use the following commands to run the BaseGA smoke case and the GA regression tests.

```bash
python -m pytest tests/test_optimizer_smoke.py -k BaseGA
python -m pytest tests/evolutionary_based/test_GA.py
```
