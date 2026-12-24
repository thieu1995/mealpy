#!/usr/bin/env python
# Created by "Thieu" at 10:11, 17/06/2022 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Prepare chronological data and evaluate a Keras forecast configuration.

Create supervised samples from consecutive observations. Each sliding
window uses its first n_steps observations as features and the next
observation as its target. The series is divided chronologically before
windowing so that later observations stay out of earlier splits.

Fit the scaler on training data and reuse it for validation and test.
The problem decodes each candidate to Keras settings, fits a fresh model,
and returns its validation error. Dividing the work this way lets the
sequential and process examples share the same objective.
"""

import keras
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from statsmodels.datasets import co2

from mealpy import FloatVar, IntegerVar, Problem, StringVar


def split_sequence(sequence, n_steps):
    windows = np.lib.stride_tricks.sliding_window_view(np.asarray(sequence), n_steps + 1)
    return windows[:, :-1], windows[:, -1]


def generate_data():
    monthly = co2.load().data["co2"].resample("MS").mean().ffill().dropna().to_numpy()[-180:]
    train, validation, test = np.split(monthly, [int(len(monthly) * 0.6), int(len(monthly) * 0.8)])
    scaler = MinMaxScaler().fit(train.reshape(-1, 1))
    return [
        split_sequence(scaler.transform(part.reshape(-1, 1)).ravel(), n_steps=3)
        for part in (train, validation, test)
    ]


def forecast_model(structure, training):
    X_train, y_train = training
    model = keras.Sequential([
        keras.Input(shape=(X_train.shape[1],)),
        keras.layers.Dense(
            int(structure["hidden_units"]),
            activation=structure["activation"],
            kernel_initializer=keras.initializers.GlorotUniform(seed=42),
        ),
        keras.layers.Dense(1, kernel_initializer=keras.initializers.GlorotUniform(seed=43)),
    ])
    optimizer = getattr(keras.optimizers, structure["optimizer"])(learning_rate=float(structure["learning_rate"]))
    model.compile(optimizer=optimizer, loss="mse")
    model.fit(
        X_train, y_train, epochs=int(structure["epochs"]), batch_size=int(structure["batch_size"]), shuffle=False, verbose=0,
    )
    return model


def forecast_mse(model, dataset):
    features, targets = dataset
    return np.mean((targets - model.predict(features, verbose=0).ravel()) ** 2)


class ForecastTuningProblem(Problem):
    def __init__(self, training, validation):
        self.training = training
        self.validation = validation
        bounds = [
            IntegerVar(lb=8, ub=24, name="batch_size"),
            IntegerVar(lb=3, ub=6, name="epochs"),
            StringVar(valid_sets=("Adam", "SGD"), name="optimizer"),
            FloatVar(lb=0.001, ub=0.03, name="learning_rate"),
            StringVar(valid_sets=("relu", "tanh"), name="activation"),
            IntegerVar(lb=4, ub=12, name="hidden_units"),
        ]
        super().__init__(bounds=bounds, minmax="min", log_to=None)

    def obj_func(self, solution):
        model = forecast_model(self.decode_solution(solution), self.training)
        return forecast_mse(model, self.validation)
