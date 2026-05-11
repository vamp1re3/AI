"""
Interactive CLI for the Adaptive AI Assistant.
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

def get_training_data() -> List[str]:
    """Basic high-quality training data for the assistant."""
    return [
        "Hello! How are you?",
        "I'm doing well, thank you for asking.",
        "What is artificial intelligence?",
        "AI is the simulation of human intelligence in machines.",
        "Tell me about machine learning.",
        "Machine learning is a subset of AI that learns from data.",
        "How do neural networks work?",
        "They process data through layers of artificial neurons.",
        "What are transformers?",
        "Transformers are a type of neural network architecture for NLP.",
        "Can you improve yourself?",
        "Yes, I have self-modification capabilities to improve my performance.",
        "How do you learn?",
        "I learn through training on text data and analyzing feedback.",
        "Who created you?",
        "I am an AI assistant built from scratch."
    ]

def main():
    print("🤖 Initializing AI Assistant...")

    # Configuration
    config_path = os.path.join('configs', 'assistant_config.yaml')
    if os.path.exists(config_path):
        config = ProductionAssistantConfig.load(config_path)
    else:
        config = ProductionAssistantConfig()
        config.save(config_path)

    # Tokenizer
    tokenizer = CharacterTokenizer()
    training_data = get_training_data()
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

    # Check if model exists, otherwise train briefly
    if os.path.exists(config.model_path):
        print(f"📂 Loading existing model from {config.model_path}...")
        assistant.load_model()
    else:
        print("🧠 No model found. Performing a quick training pass...")
        assistant.train(training_data, verbose=True)
        assistant.save_model()
        print(f"💾 Model saved to {config.model_path}")

    print("\n" + "="*50)
    print("🤖 AI ASSISTANT IS READY")
    print("Type 'exit' or 'quit' to end the conversation.")
    print("Type 'self-improve' to trigger an optimization cycle.")
    print("="*50 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ['exit', 'quit']:
                print("👋 Goodbye!")
                break

            if user_input.lower() == 'self-improve':
                print("🔧 Analyzing code and performance for improvements...")
                result = assistant.auto_improve(target_area='general_optimization')
                print(f"✅ Status: {result['status']}")
                print(f"📝 Steps: {result['steps_executed']}")
                continue

            response = assistant.respond(user_input)
            print(f"🤖 AI: {response}")

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == '__main__':
    main()
