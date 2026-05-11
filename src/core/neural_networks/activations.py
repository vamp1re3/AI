"""
Core Activation Functions.

Provides standard neural network activation functions (Sigmoid, Tanh, ReLU, Leaky ReLU)
and their corresponding derivatives for backpropagation.
"""

import numpy as np


class ActivationFunctions:
    """
    Standard activation functions and their derivatives.
    
    All methods are static to provide a functional interface for the neural network layers.
    """

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        """
        Sigmoid activation: σ(z) = 1 / (1 + e^(-z))
        
        Args:
            z: Weighted sum input.
            
        Returns:
            Activated output in range (0, 1).
        """
        # Clip input to prevent overflow in exp
        z_clipped = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    @staticmethod
    def sigmoid_derivative(a: np.ndarray) -> np.ndarray:
        """
        Derivative of sigmoid: σ'(z) = a * (1 - a), where a = σ(z).
        
        Args:
            a: Sigmoid activation values.
            
        Returns:
            Gradient values.
        """
        return a * (1.0 - a)

    @staticmethod
    def tanh(z: np.ndarray) -> np.ndarray:
        """
        Hyperbolic tangent: tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))
        
        Args:
            z: Weighted sum input.
            
        Returns:
            Activated output in range (-1, 1).
        """
        return np.tanh(z)

    @staticmethod
    def tanh_derivative(a: np.ndarray) -> np.ndarray:
        """
        Derivative of tanh: tanh'(z) = 1 - a^2, where a = tanh(z).
        
        Args:
            a: Tanh activation values.
            
        Returns:
            Gradient values.
        """
        # Ensure result stays within [0, 1] due to potential float precision errors
        return np.clip(1.0 - a**2, 0.0, 1.0)

    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        """
        Rectified Linear Unit: ReLU(z) = max(0, z)
        
        Args:
            z: Weighted sum input.
            
        Returns:
            Activated output.
        """
        return np.maximum(0.0, z)

    @staticmethod
    def relu_derivative(z: np.ndarray) -> np.ndarray:
        """
        Derivative of ReLU: 1 if z > 0, else 0.
        
        Note: This requires the PRE-activation values (z).
        
        Args:
            z: Pre-activation values.
            
        Returns:
            Gradient values.
        """
        return (z > 0).astype(float)

    @staticmethod
    def leaky_relu(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
        """
        Leaky ReLU: max(alpha * z, z)
        
        Args:
            z: Weighted sum input.
            alpha: Slope for negative values.
            
        Returns:
            Activated output.
        """
        return np.where(z > 0, z, z * alpha)

    @staticmethod
    def leaky_relu_derivative(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
        """
        Derivative of Leaky ReLU: 1 if z > 0, else alpha.
        
        Args:
            z: Pre-activation values.
            alpha: Slope for negative values.
            
        Returns:
            Gradient values.
        """
        return np.where(z > 0, 1.0, alpha)

    @classmethod
    def get_activation(cls, name: str):
        """Returns the activation function by name."""
        mapping = {
            'sigmoid': cls.sigmoid,
            'tanh': cls.tanh,
            'relu': cls.relu,
            'leaky_relu': cls.leaky_relu
        }
        func = mapping.get(name.lower())
        if not func:
            raise ValueError(f"Unknown activation function: {name}")
        return func

    @classmethod
    def get_activation_derivative(cls, name: str):
        """Returns the derivative function by name."""
        mapping = {
            'sigmoid': cls.sigmoid_derivative,
            'tanh': cls.tanh_derivative,
            'relu': cls.relu_derivative,
            'leaky_relu': cls.leaky_relu_derivative
        }
        func = mapping.get(name.lower())
        if not func:
            raise ValueError(f"Unknown activation derivative: {name}")
        return func
