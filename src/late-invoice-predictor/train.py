
from generator import InvoicesGenerator
from logistic_regression import LogisticRegression
from neural_network import NeuralNetwork

from evaluation import (
    split,
    confusion_matrix,
    accuracy,
    precision,
    recall,
    specificity,
    f1_score
)

import numpy as np


THRESHOLD = 0.45


def print_results(y_true, probabilities, loss):

    predictions = (probabilities.reshape(-1) >= THRESHOLD).astype(int)
    y_true = y_true.reshape(-1)

    print("\nTest Loss:", loss)
    print("Accuracy:", accuracy(y_true, predictions))
    print("Precision:", precision(y_true, predictions))
    print("Recall:", recall(y_true, predictions))
    print("Specificity:", specificity(y_true, predictions))
    print("F1-score:", f1_score(y_true, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))


def train_logistic(X_train, X_test, y_train, y_test):

    print("\n-------- LOGISTIC REGRESSION --------")

    model = LogisticRegression(learning_rate=0.9, epochs=1000)
    model.fit(X_train, y_train)

    z = X_test @ model.w + model.bias
    probabilities = 1 / (1 + np.exp(-z))

    loss = model.compute_loss(y_test, probabilities)

    print_results(y_test, probabilities, loss)

    return model


def train_neuralnet(X_train, X_test, y_train, y_test):

    print("\n-------- NEURAL NETWORK --------")

    model = NeuralNetwork(
        hidden_layers=(8, 6),
        learning_rate=0.01,
        epochs=1000,
        seed=42
    )
    check = model.gradient_check(
        X_train[:20],
        y_train[:20]
    )

    print("\nGradient Check:", check["passed"])
    print("Maximum error:", check["max_relative_error"])

    if not check["passed"]:
        raise RuntimeError("Gradient check failed!")

    model.fit(X_train, y_train)

    probabilities = model.forward(X_test)
    print("Mean predicted probability:", np.mean(probabilities))
    print("Actual late rate:", np.mean(y_test))

    print("Probability quantiles:")
    print(np.quantile(
        probabilities,
        [0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1]
    ))

    print("Initial training loss:", model.loss_history[0])
    print("Final training loss:", model.loss_history[-1])
    loss = model.compute_loss(y_test, probabilities)

    print_results(y_test, probabilities, loss)

    return model


def main():

    print("\n-------- GENERATING DATASET --------")

    data_gen = InvoicesGenerator(samples_num=10**5, seed=54)
    X, y = data_gen.generate_dataset()

    X_train, X_test, y_train, y_test = split(X, y)

    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print(f"Late payment rate: {np.mean(y):.2%}")

    train_logistic(X_train, X_test, y_train, y_test)
    train_neuralnet(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
