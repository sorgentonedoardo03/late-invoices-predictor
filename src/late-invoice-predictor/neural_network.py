import numpy as np

# N layers of K neurons, single output neuron only NN
class NeuralNetwork:
    def __init__(self, hidden_layers=(8,6), learning_rate=0.01,
                epochs=1000, seed=42):
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed
        self.weights = None
        self.biases = None
        self.rng = np.random.default_rng(seed=seed)
        self.activations = []
        self.z_values = []
        self.loss_history = []

   # ReLU(Rectified Linear Unit) activation function 
    def activation_f(self , x):
        return np.maximum(0,x)

    #sigmoid function
    def sigmoid(self, x ):
        return 1/(1 + np.exp(-x))

    def initialize_parameters(self, input_dim ):
        # *self.hidden_layers unpack the array , 1 is for the output final neuron  
        layer_sizes = [input_dim, *self.hidden_layers , 1]

        self.weights = []
        self.biases = []

        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i+1]

            if i == len(layer_sizes)-2: #last connection: (last hidden layer) -> (output layer)
                # for output layer it is applied a different inizialization, the Xavier init.
                scale = np.sqrt( (2.0/ ( fan_in+fan_out) ), dtype=np.float32)
                self.weights.append( 
                    self.rng.standard_normal(size=(fan_in,fan_out), dtype=np.float32)*scale
                )
            else:
                # HE inzialization, avoid to get huge values in training (gradient explosion)
                scale = np.sqrt(2.0 / fan_in, dtype=np.float32)

                self.weights.append(
                    self.rng.standard_normal(size=(fan_in,fan_out), dtype=np.float32)*scale
                )

            self.biases.append(
                np.zeros(shape= (fan_out), dtype=np.float32)
            )


    def forward(self, X ):
        self.activations = [X]
        self.z_values = []

        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            self.z_values.append( self.activations[i] @ w + b ) 

            if i == len(self.weights) - 1:
                self.activations.append(self.sigmoid(self.z_values[i]) ) # if i is last layer, use the sigmoid
            else:
                #saving the activations, needed for the backward
                self.activations.append( self.activation_f(self.z_values[i]) )
        
        return self.activations[-1]

    # Binary Cross Entropy Calculation
    def bce(self, prob, y_true):
        eps = np.finfo(np.float64).eps
        prob = np.clip(prob, eps, 1 - eps)

        loss = -(y_true * np.log(prob) + (1 - y_true) * np.log(1 - prob))
        return loss

    #total loss 
    def compute_loss(self, y_true: np.ndarray, pred: np.ndarray):
        # total_loss = -( self.bce(p,y) for p,y in zip(pred, y_true) )/y_true.shape[0]    
        # with numpy is not necessary to iterate
        y_true = y_true.reshape(-1, 1)
        total_loss = ( self.bce(pred, y_true)  )
        return np.mean(total_loss )

    # calculates the derivatives of the loss function respect to each weight 
    def backward(self, y_true ):
        y_true = y_true.reshape(-1,1)
        N = y_true.shape[0]
        
        dW = [None] * len(self.weights)
        db = [None] * len(self.biases)

        # dZ = (prediction-Y)/N for the output layer
        dZ = (self.activations[-1] - y_true) / N

        #crossing the network in reverse
        for i in reversed(range(len(self.weights))):
            dW[i] = self.activations[i].T @ dZ
            db[i] = np.sum(dZ, axis=0)

            if i > 0:
                dA = dZ @ self.weights[i].T
                dZ = dA * (self.z_values[i-1] > 0)

        return dW, db
        
    def fit(self, X, y):
        # initialize parameters  
        if self.weights is None:
            self.initialize_parameters(X.shape[1])
        
        # repeat for each epoch
        for epoch in range(self.epochs):
            # Forward
            pred = self.forward(X)

            # Compute loss
            self.loss_history.append(self.compute_loss(y_true=y, pred = pred))

            # Backward
            dw, db = self.backward(y)

            # Update weights and biases
            for i in range(len(self.weights)):

                # Update W
                self.weights[i] = self.weights[i] - self.learning_rate * dw[i] 

                # Update b
                self.biases[i] = self.biases[i] - self.learning_rate * db[i]
        
        return self     

    def predict(self, X, threshold=0.5):
        probabilities  = self.forward(X)
        predictions = (probabilities >= threshold).astype(int)
        return predictions



    
    # --------------------------------------------------
    # GRADIENT CHECK
    # --------------------------------------------------

    def gradient_check(model, X, y, epsilon=1e-3,
                    checks_per_layer=5, tolerance=1e-2, seed=42):

        y = np.asarray(y).reshape(-1, 1)

        if model.weights is None:
            model.initialize_parameters(X.shape[1])

        # Analytical gradients
        model.forward(X)
        analytical_dW, analytical_db = model.backward(y)

        rng = np.random.default_rng(seed)
        errors = []

        parameters = [
            (model.weights, analytical_dW),
            (model.biases, analytical_db)
        ]

        for params, gradients in parameters:

            for param, grad in zip(params, gradients):

                indexes = rng.choice(
                    param.size,
                    size=min(checks_per_layer, param.size),
                    replace=False
                )

                for index in indexes:

                    idx = np.unravel_index(index, param.shape)
                    original = param[idx].copy()

                    try:
                        param[idx] = original + epsilon
                        loss_plus = model.compute_loss(
                            y, model.forward(X)
                        )

                        param[idx] = original - epsilon
                        loss_minus = model.compute_loss(
                            y, model.forward(X)
                        )

                    finally:
                        param[idx] = original

                    numerical = (loss_plus - loss_minus) / (2 * epsilon)
                    analytical = grad[idx]

                    relative_error = abs(numerical - analytical) / max(
                        1e-8, abs(numerical) + abs(analytical)
                    )

                    errors.append(relative_error)

        # Restore forward cache
        model.forward(X)

        max_error = max(errors)

        return {
            "passed": max_error < tolerance,
            "max_relative_error": max_error,
            "mean_relative_error": float(np.mean(errors))
        }
