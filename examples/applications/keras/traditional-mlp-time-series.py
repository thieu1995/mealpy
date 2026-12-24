#!/usr/bin/env python
# Created by "Thieu" at 18:50, 13/12/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Train a small Keras model to predict the next value of a sequence.

Turn a univariate sequence into supervised examples by sliding a window
over it. For a window of three, [10, 20, 30] is an input and 40 is its
target. The next window uses [20, 30, 40] to predict 50.

Scale the toy sequence before training a Keras network with one hidden
layer and one linear output. Adam fits its weights by minimizing mean
squared error. The final window forecasts the next value, which the
example converts back to the original units.

Background tutorial
https://machinelearningmastery.com/how-to-develop-multilayer-perceptron-models-for-time-series-forecasting/
"""

import keras
import numpy as np

if __package__:
    from .timeseries_util import split_sequence
else:
    from timeseries_util import split_sequence


def main():
    keras.utils.set_random_seed(42)
    features, targets = split_sequence(np.arange(1, 10, dtype=float) / 10, n_steps=3)
    model = keras.Sequential([
        keras.Input(shape=(3,)), keras.layers.Dense(5, activation="relu"), keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.02), loss="mse")
    model.fit(features, targets, epochs=100, verbose=0)
    forecast = model.predict(np.array([[0.7, 0.8, 0.9]]), verbose=0).item()
    print(f"Next value = {forecast * 100:.2f}")


if __name__ == "__main__":
    main()
