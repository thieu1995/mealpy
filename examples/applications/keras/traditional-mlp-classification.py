#!/usr/bin/env python
# Created by "Thieu" at 23:57, 14/12/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Train a Keras binary classifier with backpropagation.

This example trains a multilayer perceptron on the bundled scikit-learn
breast cancer dataset. The hidden layers use ReLU, and the single sigmoid
output represents the probability of the positive class. A probability of
at least 0.5 maps to class 1.

Backpropagation and Adam minimize binary cross-entropy. The plots compare
training and validation accuracy and loss by epoch. The printed test
score comes from a separate held-out split.

Background tutorial
https://machinelearningmastery.com/display-deep-learning-model-training-history-in-keras/
"""

import keras
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .classification_data import classification_data
else:
    from classification_data import classification_data


def main():
    X_train, X_test, y_train, y_test = classification_data()
    keras.utils.set_random_seed(42)
    model = keras.Sequential([
        keras.Input(shape=(X_train.shape[1],)),
        keras.layers.Dense(12, activation="relu"),
        keras.layers.Dense(8, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    history = model.fit(X_train, y_train, validation_split=0.2, epochs=20, batch_size=32, verbose=0)
    predictions = model.predict(X_test, verbose=0).ravel() >= 0.5
    print(f"Test accuracy = {np.mean(predictions == y_test):.2%}")
    figure, axes = plt.subplots(1, 2, layout="constrained")
    for metric, axis in zip(("accuracy", "loss"), axes):
        axis.plot(history.epoch, history.history[metric], label="Training")
        axis.plot(history.epoch, history.history[f"val_{metric}"], label="Validation")
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend()
    figure.savefig("mlp-classification-history.png")
    plt.close(figure)


if __name__ == "__main__":
    main()
