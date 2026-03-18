import numpy as np 

class Neuron:

    def __init__(self, weights, bias):
        # Every Neuron has its configurable weights
        # and bias that gets added on top of the dot product of all weights*inputs
        self.weights = weights
        self.bias = bias

    # Activation through sigmoid - between 0 or 1
    # 1 - very confident thats its a yes
    # 0 - very condident that its a no
    def sigmoid(self,z):
        return 1 / (1 + np.exp(-z))

    # The Feedforward Method -> process from Input-Layer to Hidden-Layer to Output-Layer
    def feedforward(self, inputs):
        total = np.dot(self.weights, inputs) + self.bias

        return self.sigmoid(total)