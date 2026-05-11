"""
Elite Word-Level Training Script
Upgraded with more data and better convergence settings.
"""

import os
import sys
import numpy as np
import time
from typing import List

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.core.adaptive_assistant import AdaptiveAssistant
from src.core.text_processing import WordTokenizer
from src.core.language_model import MiniLanguageModel
from src.core.production import ProductionAssistantConfig

def get_word_dataset() -> List[str]:
    """Expanded conversational dataset."""
    base = [
        "hello how are you today",
        "i am doing well thank you",
        "what is your name",
        "i am an ai assistant built from scratch",
        "what is artificial intelligence",
        "ai is the simulation of human intelligence",
        "tell me about neural networks",
        "neural networks are systems of neurons that process data",
        "how do transformers work",
        "transformers use self attention to process text",
        "can you help me with coding",
        "yes i can assist with programming and logic",
        "explain machine learning",
        "machine learning is a subset of ai that learns from data",
        "what is deep learning",
        "deep learning uses multi layered neural networks",
        "who created you",
        "i was built by an ai engineer",
        "how do you learn",
        "i learn by predicting the next word in a sequence",
        "tell me a joke",
        "why did the computer go to the doctor because it had a virus",
        "what is tokenization",
        "tokenization is breaking text into words or characters",
        "goodbye have a nice day",
        "you are welcome",
        "thanks for your help",
        "the quick brown fox jumps over the lazy dog",
        "programming is the art of telling a computer what to do",
        "python is a popular language for artificial intelligence",
        "data science involves extracting insights from data",
        "big data refers to large and complex datasets",
        "cloud computing provides on demand computing resources",
        "cybersecurity protects systems and networks from attacks",
        "blockchain is a decentralized and distributed ledger",
        "the future of ai is bright and full of possibilities",
        "ethics in ai is a critical topic of discussion",
        "robotics combines engineering and computer science",
        "virtual reality creates an immersive digital environment",
        "augmented reality overlays digital info on the real world"
    ]
    # Multiply the data to give the model more "reps"
    return base * 20

def main():
    print("🧠 ELITE WORD-LEVEL UPGRADE 🧠")

    # Configuration - OVERRIDING DEFAULTS FOR BETTER LEARNING
    config = ProductionAssistantConfig(
        max_seq_len=16,
        training_epochs=500,      # Give it plenty of time
        training_batch_size=16,   # Slightly larger batches
        training_seq_length=5,
        training_val_split=0.1,   # Less validation, more training
        training_patience=100,    # DO NOT STOP EARLY
        model_path='models/word_assistant.npz'
    )

    # Tokenizer
    tokenizer = WordTokenizer()
    training_data = get_word_dataset()
    tokenizer.fit(training_data)

    vocab_path = config.model_path.replace('.npz', '_vocab.json')
    tokenizer.save(vocab_path)
    print(f"🔤 Word Vocab Size: {tokenizer.get_vocab_size()}")

    # Model Setup - Higher Capacity
    model = MiniLanguageModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=128,
        num_heads=8,
        num_layers=4,
        max_seq_len=config.max_seq_len,
        optimizer='adam'
    )

    # Assistant
    assistant = AdaptiveAssistant(
        tokenizer=tokenizer,
        language_model=model,
        config=config
    )

    print(f"🚀 Training for up to 500 epochs...")
    start_time = time.time()

    try:
        assistant.train(training_data, verbose=True)
        assistant.save_model()
        print(f"\n🏆 ELITE WORD MODEL SAVED!")
        print(f"⏰ Total Time: {(time.time() - start_time) / 60:.2f} minutes")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == '__main__':
    main()
