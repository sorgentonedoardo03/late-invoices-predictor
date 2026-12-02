# Late Invoices Predictor

A Python machine learning project for predicting late invoice payments using machine learning algorithms implemented from scratch with NumPy.

## The Problem

The project addresses a **binary classification problem**.

Given an invoice and the information available at its issuance, the goal is to estimate the probability that the invoice will be paid late.

The model learns a function:

$$
f(X) \rightarrow P(Y=1 \mid X)
$$

where:
- \(X\) represents the available invoice and customer features.
- \(Y\) is the target variable.
- \(f\) is the predictive model.
- $P(Y=1 \mid X)$ is the estimated probability of late payment.

The target variable is defined as:

$$
Y =
\begin{cases}
1 & \text{if the payment is late} \\
0 & \text{if the payment is made on or before the due date}
\end{cases}
$$  


The objective is to identify invoices with a high probability of late payment, potentially helping businesses anticipate cash flow issues and improve payment risk management.

## Dataset

The project uses a synthetic dataset generated with NumPy.

Each sample represents an invoice and contains the following features:

| Feature | Description |
|---|---|
| `invoice_amount` | Total amount of the invoice |
| `payment_terms_days` | Number of days allowed for payment |
| `customer_late_ratio` | Historical proportion of late payments by the customer |
| `customer_avg_delay` | Average payment delay of the customer |
| `customer_invoice_count` | Number of invoices previously issued to the customer |

The target variable is generated using a logistic probability model, introducing a probabilistic relationship between customer characteristics, invoice information and late payment occurrence.

This approach provides a controlled environment for developing and evaluating machine learning algorithms without relying on external datasets.

## Machine Learning Models

Two classification models are implemented from scratch using NumPy, without relying on machine learning frameworks such as scikit-learn, TensorFlow or PyTorch.

### 1. Logistic Regression

A binary classification model implemented using:

- Sigmoid activation function.
- Binary Cross-Entropy loss.
- Analytical gradient computation.
- Batch Gradient Descent.

The model provides a baseline for evaluating the performance of more complex architectures.

### 2. Multilayer Perceptron (Neural Network)

A fully connected feedforward neural network with a configurable architecture.

The current implementation uses:

$$
4 \rightarrow 8 \rightarrow 6 \rightarrow 1
$$

The network includes:

- ReLU activation for hidden layers.
- Sigmoid activation for the output layer.
- Binary Cross-Entropy loss.
- He initialization for hidden-layer weights.
- Xavier initialization for output-layer weights.
- Forward propagation.
- Backpropagation implemented using the chain rule.
- Batch Gradient Descent.

The neural network architecture can be configured by changing the number and size of hidden layers.

### Backpropagation and Gradient Verification

The neural network computes gradients manually through the chain rule.

A numerical Gradient Check is also implemented to compare analytical gradients against numerical approximations using finite differences.

This provides a way to verify the correctness of the backpropagation implementation.

## Evaluation

Model performance is evaluated using a train/test split.

The evaluation module implements the following metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted late payments that are actually late |
| Recall | Proportion of actual late payments correctly identified |
| Specificity | Proportion of on-time payments correctly identified |
| F1-score | Harmonic mean of precision and recall |
| Confusion Matrix | Breakdown of true and false predictions |
| Binary Cross-Entropy | Measures the quality of predicted probabilities |

Training loss is also tracked across epochs to monitor model convergence.

Both models are evaluated on the same dataset split to make their results comparable.

## Project Structure

```text
late-invoices-predictor/
│
├── src/
│   └── late-invoice-predictor/
│       ├── __init__.py
│       ├── generator.py
│       ├── logistic_regression.py
│       ├── neural_network.py
│       ├── evaluation.py
│       └── train.py
│
├── tests/
├── pyproject.toml
├── .gitignore
└── README.md
```

### Main Modules

- `generator.py`: Generates synthetic invoice data and target labels.
- `logistic_regression.py`: Logistic Regression implementation.
- `neural_network.py`: Configurable multilayer perceptron implementation.
- `evaluation.py`: Dataset splitting, classification metrics and model evaluation utilities.
- `train.py`: Training and comparison of the implemented models.

## Technologies

- **Python**
- **NumPy**
- **Matplotlib** (for training visualizations)

The core machine learning algorithms, including forward propagation, backpropagation and gradient descent, are implemented manually using NumPy.

## Running the Project
Clone the repository:
```bash
git clone <repository-url>
cd late-invoices-predictor
```
Create and activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate
```
Install the project and its dependencies:
```bash
pip install -e .
```bash
To install development dependencies:
```bash
pip install -e ".[dev]"
```


## Project Goals

The main goal of this project is to develop a practical understanding of machine learning algorithms by implementing their underlying mathematics rather than relying on high-level abstractions.

Particular attention is given to:

- Understanding how classification models learn from data.
- Implementing gradient-based optimization.
- Deriving and implementing backpropagation.
- Understanding matrix operations and vectorization with NumPy.
- Verifying analytical gradients numerically.
- Comparing linear and nonlinear classification models.

The project is also an opportunity to explore the trade-offs between model complexity, training performance and predictive accuracy.