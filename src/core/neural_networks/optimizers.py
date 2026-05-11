"""
Neural Network Optimization Algorithms.

Implements standard optimization strategies for training neural networks:
1. SGD: Stochastic Gradient Descent (Basic)
2. Momentum: SGD with momentum acceleration
3. RMSProp: Root Mean Square Propagation (Adaptive)
4. Adam: Adaptive Moment Estimation (State-of-the-art)
"""

from typing import Dict, Any, Optional
import numpy as np


class Optimizer:
    """
    Base optimizer interface.
    
    All optimization algorithms must implement the update method.
    """

    def __init__(self, learning_rate: float = 0.01, weight_decay: float = 0.0):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Update parameters using the given gradients."""
        raise NotImplementedError

    def set_learning_rate(self, learning_rate: float) -> None:
        """Update the learning rate for future updates."""
        self.learning_rate = learning_rate

    def _apply_regularization(self, key: str, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """Applies weight decay if applicable (typically only to weights, not biases)."""
        if self.weight_decay > 0.0 and 'weight' in key.lower():
            return grad + self.weight_decay * param
        return grad


class SGD(Optimizer):
    """Basic Stochastic Gradient Descent."""

    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        updated_params = {}
        for key in params:
            grad = self._apply_regularization(key, params[key], grads[key])
            updated_params[key] = params[key] - self.learning_rate * grad
        return updated_params


class SGDMomentum(Optimizer):
    """SGD with Momentum for accelerated convergence."""

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.9, weight_decay: float = 0.0):
        super().__init__(learning_rate, weight_decay)
        self.momentum = momentum
        self.velocity: Dict[str, np.ndarray] = {}

    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        updated_params = {}
        for key in params:
            grad = self._apply_regularization(key, params[key], grads[key])
            if key not in self.velocity:
                self.velocity[key] = np.zeros_like(params[key])

            self.velocity[key] = self.momentum * self.velocity[key] + (1.0 - self.momentum) * grad
            updated_params[key] = params[key] - self.learning_rate * self.velocity[key]
        return updated_params


class RMSProp(Optimizer):
    """Root Mean Square Propagation for adaptive learning rates."""

    def __init__(self, learning_rate: float = 0.001, beta: float = 0.9, 
                 epsilon: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(learning_rate, weight_decay)
        self.beta = beta
        self.epsilon = epsilon
        self.cache: Dict[str, np.ndarray] = {}

    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        updated_params = {}
        for key in params:
            grad = self._apply_regularization(key, params[key], grads[key])
            if key not in self.cache:
                self.cache[key] = np.zeros_like(params[key])

            self.cache[key] = self.beta * self.cache[key] + (1.0 - self.beta) * (grad ** 2)
            adaptive_grad = grad / (np.sqrt(self.cache[key]) + self.epsilon)
            updated_params[key] = params[key] - self.learning_rate * adaptive_grad
        return updated_params


class Adam(Optimizer):
    """Adaptive Moment Estimation (Standard for Deep Learning)."""

    def __init__(self, learning_rate: float = 0.001, beta1: float = 0.9, 
                 beta2: float = 0.999, epsilon: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(learning_rate, weight_decay)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m: Dict[str, np.ndarray] = {} # 1st moment
        self.v: Dict[str, np.ndarray] = {} # 2nd moment
        self.t = 0 # Time step

    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        self.t += 1
        updated_params = {}
        for key in params:
            grad = self._apply_regularization(key, params[key], grads[key])
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])

            # Momentum
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * grad
            # RMSProp
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (grad ** 2)

            # Bias correction
            m_hat = self.m[key] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1.0 - self.beta2 ** self.t)

            updated_params[key] = params[key] - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
        return updated_params


def get_optimizer(name: str, **kwargs) -> Optimizer:
    """Helper factory for retrieving an optimizer by name."""
    optimizers = {
        'sgd': SGD,
        'momentum': SGDMomentum,
        'rmsprop': RMSProp,
        'adam': Adam
    }
    
    opt_cls = optimizers.get(name.lower())
    if not opt_cls:
        raise ValueError(f"Unknown optimizer: {name}")
        
    return opt_cls(**kwargs)
