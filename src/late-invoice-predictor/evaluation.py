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