from generator import InvoicesGenerator
import numpy as np
from logistic_regression import LogisticRegression 

def split(X:np.ndarray,y:np.ndarray, percentage_split = 0.7):
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same size")
    if X is None or y is None:
        raise ValueError("Must pass X and y!")

    rng = np.random.default_rng()
    # creating an array of shuffled indexes 
    shuffle = rng.permutation(X.shape[0])

    split_index = X.shape[0]* percentage_split

    train_indexes = shuffle[:split_index]
    test_indexes = shuffle[split_index:]
    # with numpy indexes can be passed directly to [] to get the corresponding items
    X_train = X[train_indexes]
    X_test = X[test_indexes]

    y_train = y[train_indexes]
    y_test = y[test_indexes]

    return (X_train,X_test,y_train,y_test)


def train():
    print("\n\n--------GENERATING DATASET-------------\n")
    data_gen = InvoicesGenerator(samples_num=10**5, seed=54)

    X, y = data_gen.generate_dataset()

    X_train,X_test,y_test,y_train = split(X,y)

    late_rate = np.mean(y)
    print(f"Late payment rate: {late_rate:.2%}")

    print("X shape:", X.shape)
    print("y shape:", y.shape)

     
    print("\n\n--------INITIALIZING LOGISTIC REGRESSION-------------\n")
    model = LogisticRegression(learning_rate=0.6, epochs=1000)

    model.fit(X_train, y_train)

    print("Weights:", model.w)
    print("Bias:", model.bias)
    
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_accuracy = np.mean(train_predictions == y_train)
    test_accuracy = np.mean(test_predictions == y_test)

    print("Training Accuracy:", train_accuracy)
    print("Test Accuracy:", test_accuracy)
    print("Final loss:", model.loss_history[-1])



if __name__ == "__main__":
    train()