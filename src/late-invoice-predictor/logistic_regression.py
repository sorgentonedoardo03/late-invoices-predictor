import numpy as np

class LogisticRegression:
    def __init__(self, learning_rate = 0.6, epochs = 10):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.w = None
        self.bias = None
        self.loss_history = []

    def fit(self, X:np.ndarray, y:np.ndarray):
        if (X is None) or (y is None):
            raise ValueError("X and y cannot be None")
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if y.ndim != 1:
            raise ValueError("y must be a 1D array")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")

        # weights matrix
        self.w = np.zeros(X.shape[1], dtype=np.float64)
        self.bias = 0.0

        for i in range(0, self.epochs):
            #forward pass: 
            z = X @ self.w + self.bias
            # sigmoid 
            prob = 1 / ( 1 + np.exp(-z) ) 
            # loss calculation: 
            loss = self.compute_loss(probabilities = prob, y_true= y)
            self.loss_history.append(loss)
            print(f"Edo Logistic Regression - Epoch {i+1}/{self.epochs} | Loss: {loss:.6f}")
            # gradients calculation 
            dw , dbias = self.compute_gradients(X,y,prob)
            # parameters update: dw is a vector of same dim. of w and learning_rate is a scalar 
            self.w = self.w - self.learning_rate * dw
            self.bias = self.bias - self.learning_rate * dbias

        return self
    
    # Binary Cross Entropy Calculation
    def bce(self, prob, y_true):
        eps = np.finfo(np.float64).eps
        prob = np.clip(prob, eps, 1 - eps)

        loss = -(y_true * np.log(prob) + (1 - y_true) * np.log(1 - prob))
        return loss

    #total loss 
    def compute_loss(self, y_true: np.ndarray, probabilities: np.ndarray):
        # total_loss = -( self.bce(p,y) for p,y in zip(probabilities, y_true) )/y_true.shape[0]    
        # with numpy is not necessary to iterate
        total_loss = ( self.bce(probabilities, y_true)  )
        return np.mean(total_loss )

   # returns a vector of gradients of each feature 
    def compute_gradients(self, X, y_true, probabilities):
        N = y_true.shape[0]
        errors = probabilities- y_true 
        weights_grad = X.T @ errors
        weights_grad = weights_grad / N

        bias_gradient = np.sum(errors) / N

        return (weights_grad, bias_gradient)

    def predict(self, X:np.ndarray, threshold = 0.5)->np.ndarray:
        if(self.w is None):
            raise RuntimeError("error: model must fit the dataset before prediction")
        if(self.w.shape[0] != X.shape[1]): # shape not valid
            raise RuntimeError("X shape is not valid with fitted data")
        y = X @ self.w + self.bias
        y = 1 / (1 + np.exp(-y) )
        y = np.array([ 1 if  i >= threshold else 0 for i in y ])
        return y