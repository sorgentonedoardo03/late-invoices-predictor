import sys
from pathlib import Path

import numpy as np

# Makes the project's source modules importable when pytest runs from the root.
SRC_DIR = Path(__file__).resolve().parents[1] / "src" / "late-invoice-predictor"
sys.path.insert(0, str(SRC_DIR))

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
    f1_score,
)


def test_generator_output():
    generator = InvoicesGenerator(samples_num=200, seed=42)
    X, y = generator.generate_dataset()

    assert X.shape == (200, 4)
    assert y.shape == (200,)
    assert np.isfinite(X).all()
    assert set(np.unique(y)).issubset({0, 1})


def test_split():
    X = np.arange(400).reshape(100, 4)
    y = np.arange(100) % 2

    X_train, X_test, y_train, y_test = split(X, y, percentage_split=0.7)

    assert X_train.shape == (70, 4)
    assert X_test.shape == (30, 4)
    assert y_train.shape == (70,)
    assert y_test.shape == (30,)


def test_evaluation_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0])

    expected_cm = np.array([[1, 1], [1, 1]])

    assert np.array_equal(confusion_matrix(y_true, y_pred), expected_cm)
    assert accuracy(y_true, y_pred) == 0.5
    assert precision(y_true, y_pred) == 0.5
    assert recall(y_true, y_pred) == 0.5
    assert specificity(y_true, y_pred) == 0.5
    assert f1_score(y_true, y_pred) == 0.5


def test_logistic_regression():
    generator = InvoicesGenerator(samples_num=300, seed=42)
    X, y = generator.generate_dataset()
    X_train, X_test, y_train, y_test = split(X, y)

    model = LogisticRegression(learning_rate=0.1, epochs=30)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert predictions.shape == y_test.shape
    assert set(np.unique(predictions)).issubset({0, 1})
    assert np.isfinite(model.loss_history).all()


def test_neural_network_forward_and_backward():
    generator = InvoicesGenerator(samples_num=40, seed=42)
    X, y = generator.generate_dataset()

    model = NeuralNetwork(hidden_layers=(5, 3), epochs=5, seed=42)
    model.initialize_parameters(X.shape[1])

    probabilities = model.forward(X)
    dW, db = model.backward(y)

    assert probabilities.shape == (40, 1)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert len(dW) == len(model.weights)
    assert len(db) == len(model.biases)

    for gradient, weight in zip(dW, model.weights):
        assert gradient.shape == weight.shape
        assert np.isfinite(gradient).all()

    for gradient, bias in zip(db, model.biases):
        assert gradient.shape == bias.shape
        assert np.isfinite(gradient).all()


def test_neural_network_gradient_check():
    generator = InvoicesGenerator(samples_num=30, seed=42)
    X, y = generator.generate_dataset()

    model = NeuralNetwork(hidden_layers=(5, 3), seed=42)
    result = model.gradient_check(X, y)

    assert result["passed"]
    assert result["max_relative_error"] < 1e-2


def test_neural_network_training_and_prediction():
    generator = InvoicesGenerator(samples_num=100, seed=42)
    X, y = generator.generate_dataset()

    model = NeuralNetwork(
        hidden_layers=(5, 3),
        learning_rate=0.01,
        epochs=10,
        seed=42,
    )
    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (100, 1)
    assert set(np.unique(predictions)).issubset({0, 1})
    assert len(model.loss_history) == model.epochs
    assert np.isfinite(model.loss_history).all()

