"""
Ultimate Training Script - "Best of the Best"
Combines intensive data curation, extended epochs, and optimized architecture.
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
    """Generates a massive, high-quality dataset combining all knowledge bases."""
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

    # Combine and multiply to create a "massive" feel for the character model
    # (Since we are limited to character-level on a tiny transformer, repetition helps solidify patterns)
    base_data = conversations + technical_docs
    ultimate_data = []
    for _ in range(50): # Amplify the high-quality samples
        np.random.shuffle(base_data)
        ultimate_data.extend(base_data)

    return ultimate_data

def main():
    print("💎 ULTIMATE AI TRAINING COMMENCING 💎")
    print("Target: 500 Epochs | Best Datasets | Optimized Architecture")

    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('logs/ultimate', exist_ok=True)

    # Configuration - Pushing it to the limits for this architecture
    config = ProductionAssistantConfig(
        system_prompt="You are an elite AI assistant, highly optimized and knowledgeable.",
        max_seq_len=64,           # Increased context window
        response_length=48,       # Longer responses
        temperature=0.7,          # More focused sampling
        training_epochs=500,      # As requested
        training_batch_size=32,   # Stable gradients
        training_val_split=0.1,
        training_patience=100,    # High patience for deep learning
        training_seq_length=16,   # Deeper sequence dependencies
        model_path='models/ultimate_assistant.npz'
    )

    # Tokenizer
    tokenizer = CharacterTokenizer()
    training_data = get_ultimate_dataset()
    tokenizer.fit(training_data)
    print(f"🔤 Vocabulary Size: {tokenizer.get_vocab_size()}")

    # Model Architecture - "Best of the Best" for our scratch engine
    model = MiniLanguageModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=256,              # Wider model for more capacity
        num_heads=16,             # More heads for complex attention
        num_layers=6,             # Deeper network
        max_seq_len=config.max_seq_len,
        optimizer='adam',
        optimizer_params={
            'beta1': 0.9,
            'beta2': 0.999,
            'epsilon': 1e-8,
            'weight_decay': 1e-4  # Regularization to prevent overfitting on long training
        }
    )

    # Assistant
    assistant = AdaptiveAssistant(
        tokenizer=tokenizer,
        language_model=model,
        config=config,
        learning_enabled=True
    )

    print(f"\n🚀 Training on {len(training_data)} curated samples...")
    start_time = time.time()

    try:
        # Train the model
        history = assistant.train(training_data, verbose=True)

        # Save the champion model
        assistant.save_model()
        print(f"\n🏆 TRAINING COMPLETE!")
        print(f"⏰ Total Time: {(time.time() - start_time) / 60:.2f} minutes")
        print(f"💾 Champion model saved to {config.model_path}")

        # Update config to use this model by default
        config_path = os.path.join('configs', 'assistant_config.yaml')
        config.save(config_path)

        # Run a quick self-improvement cycle
        print("\n🔧 Executing post-training self-optimization...")
        assistant.auto_improve(target_area='post_training_cleanup')

    except KeyboardInterrupt:
        print("\n⏹ Training paused by user. Saving current progress...")
        assistant.save_model()
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
