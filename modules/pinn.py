import torch
import torch.nn as nn


class SedimentationPINN(nn.Module):
    def __init__(self, layers, activation="tanh"):
        super(SedimentationPINN, self).__init__()

        self.layers = nn.ModuleList()
        self.activation = nn.Tanh() if activation == "tanh" else nn.ReLU()

        # Build neural network
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i + 1]))

        # Initialize weights
        for layer in self.layers:
            self._init_weights(layer)
        # self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            nn.init.constant_(module.bias, 0.0)

    def forward(self, z, t):
        """Forward pass of the neural network"""
        X = torch.cat([z, t], dim=1)

        for i, layer in enumerate(self.layers[:-1]):
            X = self.activation(layer(X))

        X = self.layers[-1](X)
        # Apply sigmoid to ensure concentration stays between 0 and phi_max
        return (
            torch.sigmoid(X) * self.phi_max
            if hasattr(self, "phi_max")
            else torch.sigmoid(X)
        )
