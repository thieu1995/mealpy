#!/usr/bin/env python
# Created by "Thieu" at 18:49, 13/12/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Fit the weights of a small Keras forecasting model with FPA.

Use three consecutive observations to predict the fourth. The sequence
is scaled before splitting it chronologically into training and test
windows. All Keras weights and biases form a single candidate vector.
Each evaluation restores the tensor shapes and computes mean absolute
error, mean squared error, and root mean squared error on the training data.

FPA minimizes a weighted sum of those errors. It evaluates one candidate
at a time because each candidate sets weights on the same network.
The reported test RMSE uses the held-out windows and the original scale.

Background tutorial
https://machinelearningmastery.com/how-to-develop-multilayer-perceptron-models-for-time-series-forecasting/
"""

import keras
import numpy as np

from mealpy import FloatVar, FPA

if __package__:
    from .timeseries_util import split_sequence
else:
    from timeseries_util import split_sequence


def main():
    sequence = np.arange(1, 21, dtype=float) / 20
    X_train, y_train = split_sequence(sequence[:12], n_steps=3)
    X_test, y_test = split_sequence(sequence[12:], n_steps=3)
    network = keras.Sequential([
        keras.Input(shape=(3,)), keras.layers.Dense(5, activation="relu"), keras.layers.Dense(1),
    ])
    weights = network.get_weights()
    splits = np.cumsum([weight.size for weight in weights])[:-1]

    def predict(solution, features):
        network.set_weights([part.reshape(weight.shape) for part, weight in zip(np.split(solution, splits), weights)])
        return network.predict(features, verbose=0).ravel()

    def objectives(solution):
        errors = predict(solution, X_train) - y_train
        mse = np.mean(errors ** 2)
        return np.mean(np.abs(errors)), mse, np.sqrt(mse)

    n_weights = sum(weight.size for weight in weights)
    problem = {
        "obj_func": objectives,
        "bounds": FloatVar(lb=[-1.0] * n_weights, ub=[1.0] * n_weights),
        "obj_weights": [0.3, 0.2, 0.5],
        "minmax": "min",
        "log_to": None,
    }
    # The objective sets weights on a shared network, so evaluate one candidate at a time.
    best = FPA.OriginalFPA(epoch=12, pop_size=20).solve(problem, mode="single", seed=42)
    test_errors = predict(best.solution, X_test) - y_test
    print(f"Weighted training error = {best.target.fitness:.6g}")
    print(f"Test RMSE on the original scale = {np.sqrt(np.mean(test_errors ** 2)) * 200:.6g}")


if __name__ == "__main__":
    main()
