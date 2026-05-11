"""
Ultimate Training Script - "Balanced Edition"
Optimized for high performance and visible progress on a CPU.
"""

import os
import sys
import numpy as np
import time
import json
from datetime import datetime
from typing import List

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.core.adaptive_assistant import AdaptiveAssistant
from src.core.text_processing import CharacterTokenizer
from src.core.language_model import MiniLanguageModel
from src.core.production import ProductionAssistantConfig

def get_ultimate_dataset() -> List[str]:
    """Generates a high-quality dataset combining all knowledge bases."""
    conversations = [
        "Hello! How are you today?", "I'm doing well, thank you for asking. How can I help you?",
        "What is your name?", "I am an AI assistant built from scratch using NumPy and Transformers.",
        "Can you help me code?", "Certainly! I can assist with programming logic, algorithms, and AI concepts.",
        "What is artificial intelligence?", "AI is the simulation of human intelligence in machines that are programmed to think and learn.",
        "Tell me about neural networks.", "Neural networks are systems of interconnected nodes that process data like a human brain.",
        "How do transformers work?", "Transformers use self-attention to weigh the importance of different parts of input data.",
        "What is backpropagation?", "It is the algorithm used to calculate gradients and update weights in a neural network.",
        "Can you improve yourself?", "Yes, I have a self-modification system that analyzes my code to optimize performance.",
        "Explain machine learning.", "Machine learning is a field of AI where systems learn from data to make predictions or decisions.",
        "What is deep learning?", "Deep learning is a subset of machine learning using multi-layered neural networks.",
        "How do you handle memory?", "I use conversation memory to keep track of our previous messages and maintain context.",
        "What is a gradient?", "A gradient is a vector of partial derivatives that points in the direction of steepest increase of a function.",
        "What is an optimizer?", "Optimizers like Adam adjust model parameters to minimize the loss function during training.",
        "Tell me a joke.", "Why did the neural network go to school? Because it wanted to be a 'smart' system!",
        "What is NLP?", "Natural Language Processing (NLP) is the branch of AI that deals with human language.",
        "How does self-attention work?", "It allows a model to look at other words in a sequence to better understand a specific word.",
        "What is tokenization?", "Tokenization is the process of breaking text into smaller units like words or characters.",
        "What are embeddings?", "Embeddings are vector representations of text that capture semantic meanings.",
        "How is loss calculated?", "Loss functions like Cross-Entropy measure the difference between predicted and actual values.",
        "What is overfitting?", "Overfitting occurs when a model learns the training data too well but fails on new, unseen data."
    ]

    technical_docs = [
        "The Adam optimizer combines the benefits of AdaGrad and RMSProp for efficient training.",
        "Positional encoding is added to embeddings to provide sequence order information to Transformers.",
        "Layer normalization is used to stabilize the hidden state dynamics in deep networks.",
        "Dropout is a regularization technique that randomly sets neurons to zero during training.",
        "Relu is a non-linear activation function that outputs the input if it is positive, else zero.",
        "Softmax converts a vector of numbers into a vector of probabilities that sum to one.",
        "A perceptron is the simplest type of artificial neural network consisting of a single neuron.",
        "Stochastic Gradient Descent (SGD) updates parameters using a single training example at a time.",
        "The learning rate determines the size of the steps taken during optimization.",
        "Weight decay is a regularization method that adds a penalty for large weights to the loss function."
    ]

    base_data = conversations + technical_docs
    ultimate_data = []
    # Reduced repetition to 10 for better speed, still plenty for learning
    for _ in range(10):
        np.random.shuffle(base_data)
        ultimate_data.extend(base_data)

    return ultimate_data

def main():
    print("💎 BALANCED ULTIMATE TRAINING 💎")
    print("Target: 500 Epochs | Optimized for CPU Speed and Quality")

    # Configuration
    config = ProductionAssistantConfig(
        system_prompt="You are an elite AI assistant, highly optimized and knowledgeable.",
        max_seq_len=64,
        response_length=48,
        temperature=0.7,
        training_epochs=500,
        training_batch_size=64,   # Increased batch size for faster iterations
        training_val_split=0.1,
        training_patience=50,
        training_seq_length=12,   # Balanced sequence length
        model_path='models/ultimate_assistant.npz'
    )

    # Tokenizer
    tokenizer = CharacterTokenizer()
    training_data = get_ultimate_dataset()
    tokenizer.fit(training_data)

    # Save vocabulary for the model
    vocab_path = config.model_path.replace('.npz', '_vocab.json')
    tokenizer.save(vocab_path)
    print(f"📚 Vocabulary saved to {vocab_path}")

    # Optimized Model for CPU
    model = MiniLanguageModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=128,              # Balanced width
        num_heads=8,              # Balanced heads
        num_layers=4,             # Balanced depth (still double the original)
        max_seq_len=config.max_seq_len,
        optimizer='adam'
    )

    # Assistant
    assistant = AdaptiveAssistant(
        tokenizer=tokenizer,
        language_model=model,
        config=config,
        learning_enabled=True
    )

    print(f"🚀 Training on {len(training_data)} samples...")
    print("Each epoch should now take about 30-60 seconds.")

    start_time = time.time()
    try:
        assistant.train(training_data, verbose=True)
        assistant.save_model()
        print(f"\n🏆 ULTIMATE MODEL SAVED!")
        print(f"⏰ Total Time: {(time.time() - start_time) / 60:.2f} minutes")
    except KeyboardInterrupt:
        print("\n⏹ Training paused. Saving current progress...")
        assistant.save_model()

if __name__ == '__main__':
    main()
