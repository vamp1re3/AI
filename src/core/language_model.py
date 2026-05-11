"""
Mini language model wrapper for transformer-based next-token prediction.

This module provides a reusable API for training, saving, loading, and
generating text with a small transformer-based language model.
"""

import os
from typing import List, Optional

from .text_processing import TextDataset, Tokenizer
from .torch_language_model import TorchLanguageModel


class MiniLanguageModel:
    """Mini language model wrapper around a PyTorch transformer."""

    def __init__(self,
                 vocab_size: int,
                 d_model: int = 128,
                 num_heads: int = 8,
                 d_ff: int = 256,
                 num_layers: int = 4,
                 max_seq_len: int = 128,
                 learning_rate: float = 0.005,
                 optimizer: str = 'adam',
                 optimizer_params: Optional[dict] = None):
        self.model = TorchLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            learning_rate=learning_rate,
            batch_size=16,
            weight_decay=optimizer_params.get('weight_decay', 1e-4) if optimizer_params else 1e-4
        )

    def train(self,
              texts: List[str],
              tokenizer: Tokenizer,
              seq_length: int,
              epochs: int = 20,
              batch_size: int = 32,
              val_split: float = 0.2,
              patience: int = 10,
              verbose: bool = True,
              checkpoint_dir: Optional[str] = None):
        """Train the mini language model on raw text data."""
        dataset = TextDataset(texts, tokenizer)
        X, y = dataset.create_next_token_sequences(seq_length)

        if X.size == 0:
            raise ValueError('Not enough data to create training sequences.')

        return self.model.train(
            texts=texts,
            tokenizer=tokenizer,
            seq_length=seq_length,
            epochs=epochs,
            batch_size=batch_size,
            val_split=val_split,
            patience=patience,
            verbose=verbose,
            checkpoint_dir=checkpoint_dir
        )

    def generate(self,
                 initial_tokens: List[int],
                 max_new_tokens: int = 20,
                 temperature: float = 1.0,
                 sample: bool = False) -> List[int]:
        """Generate text from an initial token sequence."""
        return self.model.generate(initial_tokens,
                                   max_new_tokens=max_new_tokens,
                                   temperature=temperature,
                                   sample=sample)

    def save(self, filepath: str) -> None:
        """Save model weights to disk."""
        self.model.save(filepath)

    def load(self, filepath: str) -> None:
        """Load model weights from disk."""
        self.model.load(filepath)
