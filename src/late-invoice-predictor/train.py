from generator import InvoicesGenerator
import numpy as np
from logistic_regression import LogisticRegression 

def train():
    print("\n\n--------GENERATING DATASET-------------\n")
    data_gen = InvoicesGenerator(samples_num=10**5, seed=54)

    X, y = data_gen.generate_dataset()

    late_rate = np.mean(y)
    print(f"Late payment rate: {late_rate:.2%}")

    print("X shape:", X.shape)
    print("y shape:", y.shape)

     
    print("\n\n--------INITIALIZING LOGISTIC REGRESSION-------------\n")
    model = LogisticRegression(learning_rate=0.6, epochs=1000)

    model.fit(X, y)

    predictions = model.predict(X)

    print("Weights:", model.w)
    print("Bias:", model.bias)
    print("Accuracy:", np.mean(predictions == y))
    print("Final loss:", model.loss_history[-1])



if __name__ == "__main__":
    train()