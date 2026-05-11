"""
Word-Level Training Script
Upgrades the AI from learning letters to learning words.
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
    """Conversational dataset for word-level learning."""
    return [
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
        "thanks for your help"
    ]

def main():
    print("🧠 UPGRADING TO WORD-LEVEL INTELLIGENCE 🧠")

    # Configuration
    config = ProductionAssistantConfig(
        max_seq_len=12,           # Shorter context for words
        training_epochs=200,      # Words learn much faster than characters
        training_batch_size=8,    # Smaller batches for small word dataset
        training_seq_length=5,    # Predict 5 words ahead
        model_path='models/word_assistant.npz'
    )

    # Tokenizer - THE UPGRADE
    tokenizer = WordTokenizer()
    training_data = get_word_dataset()
    tokenizer.fit(training_data)

    vocab_path = config.model_path.replace('.npz', '_vocab.json')
    tokenizer.save(vocab_path)
    print(f"🔤 Word Vocab Size: {tokenizer.get_vocab_size()}")

    # Model Setup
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

    print(f"🚀 Training for 200 epochs (This should be VERY fast)...")
    start_time = time.time()

    try:
        assistant.train(training_data, verbose=True)
        assistant.save_model()
        print(f"\n🏆 WORD-LEVEL MODEL SAVED!")
        print(f"⏰ Total Time: {(time.time() - start_time) / 60:.2f} minutes")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == '__main__':
    main()
