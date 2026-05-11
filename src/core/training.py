"""
Training Infrastructure - Production-Ready Training Loops

Professional training requires:
1. Mini-batch processing (efficient memory usage)
2. Data shuffling (prevent overfitting to order)
3. Train/validation splits (monitor generalization)
4. Early stopping (prevent overfitting)
5. Learning rate scheduling (adapt learning during training)
6. Metrics tracking (loss curves, accuracy, etc.)
7. Checkpointing (save best models)
"""

import json
import os
import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Callable

class TrainingMetrics:
    """
    Tracks training metrics and provides analysis tools.

    Stores loss/accuracy curves and provides methods for:
    - Early stopping detection
    - Learning rate scheduling triggers
    - Best model checkpointing
    """

    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.learning_rates = []
        self.epochs = []

    def update(self, epoch: int, train_loss: float, val_loss: float = None,
               train_acc: float = None, val_acc: float = None, lr: float = None):
        """Update metrics for current epoch."""
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        if val_loss is not None:
            self.val_losses.append(val_loss)
        if train_acc is not None:
            self.train_accuracies.append(train_acc)
        if val_acc is not None:
            self.val_accuracies.append(val_acc)
        if lr is not None:
            self.learning_rates.append(lr)

    def should_early_stop(self, patience: int = 10, min_delta: float = 1e-4) -> bool:
        """
        Check if training should stop early based on validation loss.

        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement

        Returns:
            True if should stop early
        """
        if len(self.val_losses) < patience + 1:
            return False

        # Check if validation loss has improved in last 'patience' epochs
        best_loss = min(self.val_losses[:-patience])
        current_loss = self.val_losses[-1]

        return current_loss >= best_loss - min_delta

    def get_best_epoch(self) -> int:
        """Get epoch with best validation loss."""
        if not self.val_losses:
            return len(self.train_losses) - 1
        return np.argmin(self.val_losses)

    def get_convergence_info(self) -> Dict:
        """Get training convergence statistics."""
        return {
            'total_epochs': len(self.epochs),
            'final_train_loss': self.train_losses[-1] if self.train_losses else None,
            'final_val_loss': self.val_losses[-1] if self.val_losses else None,
            'best_epoch': self.get_best_epoch(),
            'best_val_loss': min(self.val_losses) if self.val_losses else None,
            'converged': len(self.val_losses) > 10 and self.val_losses[-1] < self.val_losses[0] * 0.1
        }

class LearningRateScheduler:
    """
    Learning rate scheduling strategies.

    Reduces learning rate during training to allow fine-tuning:
    - Step decay: Reduce by factor every N epochs
    - Exponential decay: Exponential reduction
    - Cosine annealing: Smooth cosine curve
    - Reduce on plateau: Reduce when validation loss stops improving
    """

    def __init__(self, initial_lr: float, strategy: str = 'step', **kwargs):
        self.initial_lr = initial_lr
        self.strategy = strategy
        self.current_lr = initial_lr
        self.epoch = 0

        # Strategy-specific parameters
        if strategy == 'step':
            self.step_size = kwargs.get('step_size', 50)
            self.gamma = kwargs.get('gamma', 0.5)
        elif strategy == 'exponential':
            self.gamma = kwargs.get('gamma', 0.95)
        elif strategy == 'cosine':
            self.t_max = kwargs.get('t_max', 100)
        elif strategy == 'plateau':
            self.patience = kwargs.get('patience', 10)
            self.factor = kwargs.get('factor', 0.5)
            self.min_lr = kwargs.get('min_lr', 1e-6)
            self.best_loss = float('inf')
            self.wait = 0

    def step(self, val_loss: float = None) -> float:
        """Update learning rate and return new value."""
        self.epoch += 1

        if self.strategy == 'step':
            if self.epoch % self.step_size == 0:
                self.current_lr *= self.gamma
        elif self.strategy == 'exponential':
            self.current_lr = self.initial_lr * (self.gamma ** self.epoch)
        elif self.strategy == 'cosine':
            self.current_lr = self.initial_lr * 0.5 * (1 + np.cos(np.pi * self.epoch / self.t_max))
        elif self.strategy == 'plateau' and val_loss is not None:
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.wait = 0
            else:
                self.wait += 1
                if self.wait >= self.patience:
                    self.current_lr = max(self.current_lr * self.factor, self.min_lr)
                    self.wait = 0

        return max(self.current_lr, 1e-8)  # Prevent LR from going too low

class DataLoader:
    """
    Handles data loading, shuffling, and batching.

    Provides efficient mini-batch training with:
    - Data shuffling between epochs
    - Train/validation splitting
    - Batch size control
    - Memory-efficient processing
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int = 32,
                 val_split: float = 0.2, shuffle: bool = True):
        """
        Initialize data loader.

        Args:
            X: Input features
            y: Target labels
            batch_size: Size of mini-batches
            val_split: Fraction of data for validation
            shuffle: Whether to shuffle data
        """
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Split data
        n_samples = len(X)
        n_val = int(n_samples * val_split)
        n_train = n_samples - n_val

        indices = np.arange(n_samples)
        if shuffle:
            np.random.shuffle(indices)

        train_indices = indices[:n_train]
        val_indices = indices[n_train:]

        self.X_train = X[train_indices]
        self.y_train = y[train_indices]
        self.X_val = X[val_indices]
        self.y_val = y[val_indices]

        self.n_train = n_train
        self.n_val = n_val

    def get_train_batches(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generator for training batches."""
        indices = np.arange(self.n_train)
        if self.shuffle:
            np.random.shuffle(indices)

        for i in range(0, self.n_train, self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            yield self.X_train[batch_indices], self.y_train[batch_indices]

    def get_val_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get full validation set."""
        return self.X_val, self.y_val

    def get_train_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get full training set."""
        return self.X_train, self.y_train

class Trainer:
    """
    Production-ready training orchestrator.

    Handles the complete training pipeline:
    - Data loading and batching
    - Training loop with mini-batches
    - Validation monitoring
    - Early stopping
    - Learning rate scheduling
    - Metrics tracking
    - Model checkpointing
    """

    def __init__(self, model, loss_fn: Optional[Callable] = None,
                 learning_rate: float = 0.001, batch_size: int = 32,
                 checkpoint_dir: Optional[str] = None):
        """
        Initialize trainer.

        Args:
            model: Neural network model to train
            loss_fn: Optional loss function for validation evaluation
            learning_rate: Initial learning rate
            batch_size: Mini-batch size
            checkpoint_dir: Directory where best model checkpoints will be saved
        """
        self.model = model
        self.loss_fn = loss_fn
        self.batch_size = batch_size
        self.checkpoint_dir = checkpoint_dir

        # Initialize components
        self.metrics = TrainingMetrics()
        self.lr_scheduler = LearningRateScheduler(learning_rate, strategy='plateau')
        self.data_loader = None  # Set during fit()

        # Training state
        self.best_model_state = None
        self.best_val_loss = float('inf')
        self.best_checkpoint_path = None

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 100,
            val_split: float = 0.2, patience: int = 20, verbose: bool = True) -> TrainingMetrics:
        """
        Train the model.

        Args:
            X: Training features
            y: Training targets
            epochs: Maximum number of epochs
            val_split: Validation split fraction
            patience: Early stopping patience
            verbose: Print progress

        Returns:
            TrainingMetrics object with full training history
        """
        self.data_loader = DataLoader(X, y, self.batch_size, val_split)

        start_time = time.time()

        for epoch in range(epochs):
            train_loss, train_acc = self._train_epoch()
            val_loss, val_acc = self._validate()

            current_lr = self.lr_scheduler.step(val_loss)
            self._update_optimizer_lr(current_lr)

            self.metrics.update(epoch, train_loss, val_loss, train_acc, val_acc, current_lr)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self._get_model_state()
                if self.checkpoint_dir is not None:
                    self.best_checkpoint_path = self.save_checkpoint(epoch, val_loss)

            epoch_pct = (epoch + 1) / epochs * 100.0
            progress_data = {
                'epoch': epoch + 1,
                'total_epochs': epochs,
                'percentage': round(epoch_pct, 1),
                'train_loss': float(train_loss),
                'val_loss': float(val_loss),
                'train_accuracy': float(train_acc),
                'val_accuracy': float(val_acc),
                'learning_rate': float(current_lr),
                'timestamp': time.time()
            }

            if self.checkpoint_dir is not None:
                progress_path = os.path.join(self.checkpoint_dir, 'training_progress.json')
                os.makedirs(self.checkpoint_dir, exist_ok=True)
                with open(progress_path, 'w', encoding='utf-8') as progress_file:
                    json.dump(progress_data, progress_file, indent=2)

            if verbose:
                elapsed = time.time() - start_time
                print(f"Epoch {epoch + 1:3d}/{epochs:3d} ({epoch_pct:5.1f}%): "
                      f"Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}, "
                      f"Train Acc={train_acc:.1%}, Val Acc={val_acc:.1%}, "
                      f"LR={current_lr:.6f}, Time={elapsed:.1f}s")

            if self.metrics.should_early_stop(patience):
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1} (patience={patience})")
                break

        if self.best_model_state is not None:
            self._set_model_state(self.best_model_state)

        return self.metrics

    def _train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch. Returns (avg_loss, accuracy)."""
        total_loss = 0
        correct = 0
        total_samples = 0

        for X_batch, y_batch in self.data_loader.get_train_batches():
            # Forward + backward + update
            loss = self.model.train_step(X_batch, y_batch)
            total_loss += loss * len(X_batch)

            # Calculate accuracy from cached predictions if available
            if hasattr(self.model, 'last_predictions'):
                predictions = self.model.last_predictions
            else:
                predictions = self.model.predict(X_batch)

            correct += np.sum(predictions == y_batch)
            total_samples += len(X_batch)

        avg_loss = total_loss / total_samples
        accuracy = correct / total_samples

        return avg_loss, accuracy

    def _validate(self) -> Tuple[float, float]:
        """Validate on validation set. Returns (avg_loss, accuracy)."""
        X_val, y_val = self.data_loader.get_val_data()

        if hasattr(self.model, 'forward') and hasattr(self.model, 'compute_loss'):
            _, _, probs = self.model.forward(X_val)
            predictions = np.argmax(probs, axis=1)
            accuracy = np.mean(predictions == y_val)
            val_loss = self.model.compute_loss(probs, y_val)
            return val_loss, accuracy

        # Fallback if the model does not expose forward/compute_loss
        predictions = self.model.predict(X_val)
        accuracy = np.mean(predictions == y_val)
        val_loss = self._compute_loss(X_val, y_val)
        return val_loss, accuracy

    def _compute_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute loss for a dataset using available loss functions."""
        if self.loss_fn is not None:
            return float(self.loss_fn(self.model, X, y))

        if hasattr(self.model, 'compute_loss'):
            result = self.model.forward(X)
            if isinstance(result, tuple) and len(result) > 0:
                probs = result[-1]
                return self.model.compute_loss(probs, y)

        return 1.0 - np.mean(self.model.predict(X) == y)

    def _get_model_state(self) -> Dict:
        """Get current model parameters."""
        if hasattr(self.model, 'get_state'):
            return self.model.get_state()

        state = {}
        for key, value in vars(self.model).items():
            if isinstance(value, np.ndarray):
                state[key] = value.copy()
        return state

    def _set_model_state(self, state: Dict):
        """Restore model parameters."""
        if hasattr(self.model, 'set_state'):
            self.model.set_state(state)
            return

        for key, value in state.items():
            if hasattr(self.model, key):
                setattr(self.model, key, value.copy() if isinstance(value, np.ndarray) else value)

    def save_checkpoint(self, epoch: int, val_loss: float) -> str:
        """Save the current best model checkpoint."""
        if self.checkpoint_dir is None:
            raise ValueError('checkpoint_dir must be set to save checkpoints.')

        import os
        import numpy as np

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        file_name = f"checkpoint_epoch_{epoch}_val_{val_loss:.6f}.npz"
        checkpoint_path = os.path.join(self.checkpoint_dir, file_name)
        state = self._get_model_state()
        np.savez(checkpoint_path, **state)
        return checkpoint_path

    def load_checkpoint(self, filepath: str) -> None:
        """Load a checkpoint from disk."""
        import numpy as np

        loaded = np.load(filepath, allow_pickle=True)
        state = {key: loaded[key] for key in loaded.files}
        self._set_model_state(state)

    def _update_optimizer_lr(self, learning_rate: float) -> None:
        """Propagate learning rate updates to the model optimizer if available."""
        optimizer = getattr(self.model, 'optimizer', None)
        if optimizer is not None and hasattr(optimizer, 'set_learning_rate'):
            optimizer.set_learning_rate(learning_rate)
