#!/usr/bin/env python
# Created by "Thieu" at 23:59, 14/12/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Tune a Keras time-series forecast on a validation window with FPA.

Forecast the next observation of a univariate sequence using three
preceding values. Here MEALPY searches training settings for Keras.
The mixed search space includes batch size, epochs, optimizer, learning
rate, activation, and hidden-layer width.

One fitness evaluation fits a new network on the training period and
scores it on a later validation period. FPA minimizes validation mean
squared error. The test period is used after a configuration is selected.
The encoding has a fixed length. To explore different numbers of layers,
a problem can reserve positions for a maximum number of layers and use
a separate integer to select how many of those positions are active.

Background tutorial
https://machinelearningmastery.com/how-to-develop-multilayer-perceptron-models-for-time-series-forecasting/
"""

from mealpy import FPA

if __package__:
    from .timeseries_util import ForecastTuningProblem, forecast_model, forecast_mse, generate_data
else:
    from timeseries_util import ForecastTuningProblem, forecast_model, forecast_mse, generate_data


def main():
    training, validation, test = generate_data()
    problem = ForecastTuningProblem(training, validation)
    best = FPA.OriginalFPA(epoch=3, pop_size=10).solve(problem, seed=42)
    params = problem.decode_solution(best.solution)
    model = forecast_model(params, training)
    print(f"Forecast configuration = {params}")
    print(f"Validation MSE = {best.target.fitness:.6g}")
    print(f"Test MSE = {forecast_mse(model, test):.6g}")


if __name__ == "__main__":
    main()
