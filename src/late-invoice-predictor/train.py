from generator import InvoicesGenerator
import numpy as np
from logistic_regression import LogisticRegression 
from evaluation import confusion_matrix, split

def train_logistic():
    print("\n\n--------GENERATING DATASET-------------\n")
    data_gen = InvoicesGenerator(samples_num=10**5, seed=54)

    X, y = data_gen.generate_dataset()

    X_train, X_test, y_train, y_test = split(X, y)

    late_rate = np.mean(y)
    print(f"Late payment rate: {late_rate:.2%}")

    print("X shape:", X.shape)
    print("y shape:", y.shape)

     
    print("\n\n--------INITIALIZING LOGISTIC REGRESSION-------------\n")
    model = LogisticRegression(learning_rate=0.9, epochs=1000)

    model.fit(X_train, y_train)

    # Calculate probabilities on test set
    z_test = X_test @ model.w + model.bias
    probabilities = 1 / (1 + np.exp(-z_test))

    test_loss = model.compute_loss(y_test, probabilities)

    print("Test Loss:", test_loss)
    print("Mean predicted probability:", np.mean(probabilities))
    print("Actual late rate:", np.mean(y_test))

    print("Probability quantiles:")
    print(np.quantile(probabilities, [0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1]))

    print("Weights:", model.w)
    print("Bias:", model.bias)
    
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test, threshold=0.45)

    train_accuracy = np.mean(train_predictions == y_train)
    test_accuracy = np.mean(test_predictions == y_test)

    print("Training Accuracy:", train_accuracy)
    print("Test Accuracy:", test_accuracy)
    print("Final loss:", model.loss_history[-1])

    cm = confusion_matrix(y_test, test_predictions)

    tn, fp, fn, tp = cm.ravel()

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * (precision * recall) / (precision + recall)

    print("\nConfusion Matrix:")
    print(cm)

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

if __name__ == "__main__":
    train_logistic()
    