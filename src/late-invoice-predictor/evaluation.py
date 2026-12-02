import numpy as np

def confusion_matrix(y_true, y_pred):
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))

    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))

    return np.array([
        [tn, fp],
        [fn, tp]
    ])

def split(X:np.ndarray,y:np.ndarray, percentage_split = 0.7):
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same size")
    if X is None or y is None:
        raise ValueError("Must pass X and y!")

    rng = np.random.default_rng()
    # creating an array of shuffled indexes 
    shuffle = rng.permutation(X.shape[0])

    split_index = int(X.shape[0]* percentage_split)

    train_indexes = shuffle[:split_index]
    test_indexes = shuffle[split_index:]
    # with numpy indexes can be passed directly to [] to get the corresponding items
    X_train = X[train_indexes]
    X_test = X[test_indexes]

    y_train = y[train_indexes]
    y_test = y[test_indexes]

    return (X_train,X_test,y_train,y_test)

def _prepare_labels(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same size")

    return y_true, y_pred


def accuracy(y_true, y_pred):
    y_true, y_pred = _prepare_labels(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    total = tn + fp + fn + tp
    return (tp + tn) / total if total else 0.0


def precision(y_true, y_pred):
    y_true, y_pred = _prepare_labels(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return tp / (tp + fp) if (tp + fp) else 0.0


def recall(y_true, y_pred):
    y_true, y_pred = _prepare_labels(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return tp / (tp + fn) if (tp + fn) else 0.0


def specificity(y_true, y_pred):
    y_true, y_pred = _prepare_labels(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return tn / (tn + fp) if (tn + fp) else 0.0


def f1_score(y_true, y_pred):
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)

    return 2 * p * r / (p + r) if (p + r) else 0.0


def evaluate(model, X, y, threshold=0.5):
    probabilities = model.forward(X)

    predictions = (probabilities >= threshold).astype(int)

    loss = model.compute_loss(y, probabilities)

    y_true, y_pred = _prepare_labels(y, predictions)

    cm = confusion_matrix(y_true, y_pred)

    return {
        "loss": float(loss),
        "confusion_matrix": cm,
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "specificity": specificity(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred)
    }

def plot_loss(loss_history):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 5))
    plt.plot(loss_history)

    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy")
    plt.title("Training Loss")
    plt.grid(True)

    plt.show()