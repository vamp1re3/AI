import os
import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

from .text_processing import TextDataset, Tokenizer
from .training import TrainingMetrics


class TransformerLanguageModel(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 d_model: int = 128,
                 num_heads: int = 8,
                 num_layers: int = 4,
                 d_ff: int = 256,
                 max_seq_len: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='relu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        batch_size, seq_length = input_ids.size()
        position_ids = torch.arange(seq_length, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_length)
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        x = x + self.position_embedding(position_ids)
        x = self.dropout(x).transpose(0, 1)

        mask = self._generate_square_subsequent_mask(seq_length, input_ids.device)
        output = self.transformer(x, mask=mask)
        output = output.transpose(0, 1)  # (batch, seq, d_model)
        logits = self.fc_out(output[:, -1, :])
        return logits

    def _generate_square_subsequent_mask(self, size: int, device: torch.device) -> torch.Tensor:
        mask = torch.triu(torch.full((size, size), float('-inf'), device=device), diagonal=1)
        return mask

    def generate(self,
                 initial_tokens: torch.Tensor,
                 max_new_tokens: int = 20,
                 temperature: float = 1.0,
                 sample: bool = False) -> torch.Tensor:
        self.eval()
        generated = initial_tokens.clone().to(next(self.parameters()).device)

        with torch.no_grad():
            for _ in range(max_new_tokens):
                context = generated[:, -self.max_seq_len:]
                logits = self.forward(context)
                if temperature != 1.0:
                    logits = logits / max(temperature, 1e-8)

                probs = torch.softmax(logits, dim=-1)
                if sample:
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(probs, dim=-1, keepdim=True)

                generated = torch.cat([generated, next_token], dim=-1)

        return generated


class TorchTrainer:
    def __init__(self,
                 model: TransformerLanguageModel,
                 learning_rate: float = 1e-3,
                 batch_size: int = 32,
                 weight_decay: float = 1e-4,
                 device: Optional[torch.device] = None):
        self.model = model
        self.batch_size = batch_size
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def fit(self,
            X: 'np.ndarray',
            y: 'np.ndarray',
            epochs: int = 10,
            val_split: float = 0.2,
            patience: int = 5,
            verbose: bool = True) -> TrainingMetrics:
        X_tensor = torch.tensor(X, dtype=torch.long)
        y_tensor = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(X_tensor, y_tensor)

        if len(dataset) == 0:
            raise ValueError('Not enough data to create training sequences.')

        val_count = int(len(dataset) * val_split)
        train_count = len(dataset) - val_count
        train_dataset, val_dataset = random_split(dataset, [train_count, val_count])

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        metrics = TrainingMetrics()
        best_val_loss = float('inf')
        epochs_without_improve = 0

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            total_correct = 0
            total_samples = 0

            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = self.criterion(logits, y_batch)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item() * X_batch.size(0)
                predictions = torch.argmax(logits, dim=-1)
                total_correct += (predictions == y_batch).sum().item()
                total_samples += X_batch.size(0)

            train_loss = total_loss / max(total_samples, 1)
            train_acc = total_correct / max(total_samples, 1)

            val_loss, val_acc = self._evaluate(val_loader)

            metrics.update(epoch, train_loss, val_loss, train_acc, val_acc, self.optimizer.param_groups[0]['lr'])

            if verbose:
                print(f"Epoch {epoch + 1}/{epochs}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, "
                      f"Train Acc={train_acc:.1%}, Val Acc={val_acc:.1%}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= patience:
                    if verbose:
                        print(f"Early stopping after {epoch + 1} epochs")
                    break

        return metrics

    def _evaluate(self, val_loader: DataLoader) -> (float, float):
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                logits = self.model(X_batch)
                loss = self.criterion(logits, y_batch)

                total_loss += loss.item() * X_batch.size(0)
                predictions = torch.argmax(logits, dim=-1)
                total_correct += (predictions == y_batch).sum().item()
                total_samples += X_batch.size(0)

        return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


class TorchLanguageModel:
    def __init__(self,
                 vocab_size: int,
                 d_model: int = 128,
                 num_heads: int = 8,
                 d_ff: int = 256,
                 num_layers: int = 4,
                 max_seq_len: int = 128,
                 learning_rate: float = 0.005,
                 batch_size: int = 16,
                 weight_decay: float = 1e-4):
        self.vocab_size = vocab_size
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = TransformerLanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            max_seq_len=max_seq_len
        ).to(self.device)

        self.trainer = TorchTrainer(
            self.model,
            learning_rate=learning_rate,
            batch_size=batch_size,
            weight_decay=weight_decay,
            device=self.device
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
        dataset = TextDataset(texts, tokenizer)
        X, y = dataset.create_next_token_sequences(seq_length)

        if X.size == 0:
            raise ValueError('Not enough data to create training sequences.')

        self.trainer.batch_size = batch_size
        self.trainer.optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        metrics = self.trainer.fit(X, y, epochs=epochs, val_split=val_split, patience=patience, verbose=verbose)

        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            self.save(os.path.join(checkpoint_dir, 'torch_language_model.pt'))

        return metrics

    def generate(self,
                 initial_tokens: List[int],
                 max_new_tokens: int = 20,
                 temperature: float = 1.0,
                 sample: bool = False):
        self.model.eval()
        token_tensor = torch.tensor(initial_tokens, dtype=torch.long, device=self.device).unsqueeze(0)
        generated = self.model.generate(token_tensor, max_new_tokens=max_new_tokens,
                                        temperature=temperature, sample=sample)
        return generated.squeeze(0).cpu().numpy()

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        torch.save(self.model.state_dict(), filepath)

    def load(self, filepath: str) -> None:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f'Checkpoint not found: {filepath}')
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        self.model.to(self.device)
