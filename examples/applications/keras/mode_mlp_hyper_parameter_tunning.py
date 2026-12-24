#!/usr/bin/env python
# Created by "Thieu" at 10:50, 17/06/2022 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Compare sequential evaluation and process workers for Keras forecast tuning.

Use the same forecasting problem, search budget, and seed in both modes.
Each candidate trains its own network. Single mode evaluates candidates
sequentially, while process mode distributes evaluation across workers.
Search trajectories can differ between these modes because they update the
population at different times.

The table records validation error and elapsed time. The short budget
keeps the example runnable and illustrates that worker startup can matter.
"""

from pathlib import Path
from time import perf_counter

from pandas import DataFrame

from mealpy import WOA

if __package__:
    from .timeseries_util import ForecastTuningProblem, generate_data
else:
    from timeseries_util import ForecastTuningProblem, generate_data


def main():
    training, validation, _ = generate_data()
    problem = ForecastTuningProblem(training, validation)
    rows = []
    for mode in ("single", "process"):
        start = perf_counter()
        optimizer = WOA.OriginalWOA(epoch=2, pop_size=10)
        best = optimizer.solve(problem, mode=mode, n_workers=2, seed=42)
        rows.append({"mode": mode, "validation_mse": best.target.fitness, "seconds": perf_counter() - start})
    results = DataFrame(rows)
    destination = Path("history") / "forecast_tuning_by_mode.csv"
    destination.parent.mkdir(exist_ok=True)
    results.to_csv(destination, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
