import numpy as np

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
        A = X
        Z = None
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            Z = A @ w + b

            if i == len(self.weights) - 1:
                A = self.sigmoid(Z) # if i is last layer, use the sigmoid
            else:
                A = self.activation_f(Z)
        return A

    def fit(self):
        ...


    def compute_loss(self ):
        ...

    def backward(self ):
        

    def predict(self):
        ...