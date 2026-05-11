"""
Fast Training Script to improve AI response quality quickly.
"""

import os
import sys
import numpy as np
from typing import List

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.core.adaptive_assistant import AdaptiveAssistant
from src.core.text_processing import CharacterTokenizer
from src.core.language_model import MiniLanguageModel
from src.core.production import ProductionAssistantConfig

def get_improved_dataset() -> List[str]:
    """Higher quality dataset for faster learning."""
    return [
        "Hello! How are you today?",
        "I'm doing well, thank you for asking. How can I help you?",
        "I need assistance with understanding artificial intelligence.",
        "I'd be happy to explain AI to you. Artificial Intelligence refers to the simulation of human intelligence in machines.",
        "That sounds interesting. Can you tell me more about machine learning?",
        "Certainly! Machine learning is a subset of AI that enables systems to learn from data without being explicitly programmed.",
        "How do neural networks work?",
        "Neural networks are inspired by the human brain. They consist of interconnected nodes called neurons that process information.",
        "What is deep learning?",
        "Deep learning uses neural networks with multiple layers to model complex patterns in data.",
        "Can you explain natural language processing?",
        "Natural language processing, or NLP, is a field of AI that focuses on the interaction between computers and human language.",
        "What are transformers in AI?",
        "Transformers are a type of neural network architecture that has revolutionized natural language processing tasks.",
        "How does the AI learn and improve?",
        "The AI learns through training on data and can modify its own code to improve performance over time.",
        "What is self-modification in AI?",
        "Self-modification refers to an AI system's ability to analyze and improve its own code and behavior.",
        "Can you tell me about your capabilities?",
        "I can assist with conversations, answer questions, learn from interactions, and continuously improve myself.",
        "How do you handle feedback?",
        "I analyze feedback to understand what works well and what needs improvement, then adapt accordingly.",
        "What makes you different from other AI systems?",
        "My self-modification capabilities allow me to evolve and improve beyond my initial programming.",
        "The transformer architecture uses self-attention mechanisms to process sequential data efficiently.",
        "Backpropagation calculates gradients by applying the chain rule through the network layers.",
        "Optimization algorithms like Adam combine momentum and adaptive learning rates for efficient training.",
        "Regularization techniques prevent overfitting by adding constraints to the learning process.",
        "Data preprocessing is crucial for preparing raw data for machine learning algorithms.",
        "Feature engineering involves creating meaningful input representations for learning algorithms.",
    ]

def main():
    print("🚀 Starting Fast Training (50 Epochs)...")

    # Configuration
    config_path = os.path.join('configs', 'assistant_config.yaml')
    if os.path.exists(config_path):
        config = ProductionAssistantConfig.load(config_path)
    else:
        config = ProductionAssistantConfig()

    # Override for fast training
    config.training_epochs = 50
    config.training_batch_size = 16
    config.training_patience = 10

    # Tokenizer
    tokenizer = CharacterTokenizer()
    training_data = get_improved_dataset()
    tokenizer.fit(training_data)

    # Model
    model = MiniLanguageModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=128,
        num_heads=8,
        num_layers=4,
        max_seq_len=config.max_seq_len,
        optimizer=config.optimizer,
        optimizer_params=config.optimizer_params
    )

    # Assistant
    assistant = AdaptiveAssistant(
        tokenizer=tokenizer,
        language_model=model,
        config=config,
        learning_enabled=True
    )

    # Train
    print(f"📊 Training on {len(training_data)} samples for 50 epochs...")
    assistant.train(training_data, verbose=True)

    # Save the improved model
    assistant.save_model()
    print(f"✅ Fast training complete! Model saved to {config.model_path}")
    print("You can now run 'python run_ai.py' for better responses.")

if __name__ == '__main__':
    main()
