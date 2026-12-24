#!/usr/bin/env python
# Created by "Thieu" at 23:58, 14/12/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Use GWO to fit the weights of a small Keras binary classifier.

A candidate contains all the weights and biases of a small binary
classifier. To score it, split the flat candidate at the original tensor
sizes, reshape each piece, and load the tensors into the Keras model.
The single sigmoid output gives one probability per row. Threshold at
0.5 to produce the predicted class.

GWO maximizes training accuracy directly. Each evaluation sets weights
on the same network, so evaluations are sequential. The best weights are
scored once on the separate test data.

Background tutorial
https://machinelearningmastery.com/display-deep-learning-model-training-history-in-keras/
"""

import keras
import numpy as np

from mealpy import FloatVar, GWO

if __package__:
    from .classification_data import classification_data
else:
    from classification_data import classification_data


def main():
    X_train, X_test, y_train, y_test = classification_data()
    network = keras.Sequential([
        keras.Input(shape=(X_train.shape[1],)),
        keras.layers.Dense(5, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    weights = network.get_weights()
    splits = np.cumsum([weight.size for weight in weights])[:-1]

    def predict(solution, features):
        network.set_weights([part.reshape(weight.shape) for part, weight in zip(np.split(solution, splits), weights)])
        return network.predict(features, verbose=0).ravel() >= 0.5

    def accuracy(solution):
        return np.mean(predict(solution, X_train) == y_train)

    n_weights = sum(weight.size for weight in weights)
    problem = {
        "obj_func": accuracy,
        "bounds": FloatVar(lb=[-1.0] * n_weights, ub=[1.0] * n_weights),
        "minmax": "max",
        "log_to": None,
    }
    # Each fitness evaluation sets weights on the same Keras model.
    best = GWO.OriginalGWO(epoch=8, pop_size=16).solve(problem, mode="single", seed=42)
    print(f"Training accuracy = {best.target.fitness:.2%}")
    print(f"Test accuracy = {np.mean(predict(best.solution, X_test) == y_test):.2%}")


if __name__ == "__main__":
    main()
