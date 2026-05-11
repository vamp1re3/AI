"""
Interactive CLI for the Adaptive AI Assistant (Word-Level Edition).
"""

import os
import sys
import numpy as np
from typing import List

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.core.adaptive_assistant import AdaptiveAssistant
from src.core.text_processing import WordTokenizer, CharacterTokenizer
from src.core.language_model import MiniLanguageModel
from src.core.production import ProductionAssistantConfig

def main():
    print("🤖 Initializing AI Assistant...")

    # Priority: Word model > Ultimate character model
    word_model = 'models/word_assistant.npz'
    ultimate_model = 'models/ultimate_assistant.npz'

    if os.path.exists(word_model):
        model_to_use = word_model
        print("🧠 Word-Level model detected! High coherence mode.")
        tokenizer_type = WordTokenizer
    elif os.path.exists(ultimate_model):
        model_to_use = ultimate_model
        print("💎 Character-Level 'Ultimate' model detected.")
        tokenizer_type = CharacterTokenizer
    else:
        print("❌ No model found. Run 'python train_word_level.py' first!")
        return

    # Configuration
    config_path = os.path.join('configs', 'assistant_config.yaml')
    if os.path.exists(config_path):
        config = ProductionAssistantConfig.load(config_path)
    else:
        config = ProductionAssistantConfig()

    config.model_path = model_to_use
    config.temperature = 0.5 # A bit of creativity for words
    config.sample = True     # Sampling works better for word models

    vocab_path = model_to_use.replace('.npz', '_vocab.json')

    # Tokenizer
    tokenizer = tokenizer_type()
    if os.path.exists(vocab_path):
        tokenizer.load(vocab_path)
    else:
        print("❌ Vocab file missing.")
        return

    # Model Setup
    model = MiniLanguageModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=128,
        num_heads=8,
        num_layers=4,
        max_seq_len=config.max_seq_len,
        optimizer=config.optimizer
    )

    # Assistant
    assistant = AdaptiveAssistant(
        tokenizer=tokenizer,
        language_model=model,
        config=config
    )

    assistant.load_model()
    print(f"✅ Ready to chat.")

    print("\n" + "="*50)
    print("🤖 AI ASSISTANT ONLINE (Word-Level Intelligence)")
    print("="*50 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input: continue
            if user_input.lower() in ['exit', 'quit']: break

            response = assistant.respond(user_input)
            print(f"🤖 AI: {response}")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == '__main__':
    main()
