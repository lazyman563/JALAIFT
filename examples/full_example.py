"""
examples/full_example.py
-------------------------
A full-featured JALAIFT AI example showcasing:
- Custom plugins
- Memory usage
- Training pipeline
- Lifecycle hooks
- Chat interface

Run:
    python examples/full_example.py
"""

import sys
sys.path.insert(0, "..")

from jalaift import JALAIFTBase, ChatInterface, TrainingPipeline
from jalaift.training.pipeline import Dataset
from jalaift.plugins.plugin_manager import JALAIFTPlugin
from typing import Dict, List


# ─── Custom Plugin ────────────────────────────────────────────────────────────

class UpperCasePlugin(JALAIFTPlugin):
    """Makes every response LOUD."""
    name = "uppercase"
    plugin_type = "output"
    priority = 100

    def process(self, text: str) -> str:
        return text.upper()


# ─── Your AI ─────────────────────────────────────────────────────────────────

class MyFullAI(JALAIFTBase):

    def on_init(self):
        # Register plugins
        from jalaift.plugins import TrimPlugin, LoggerPlugin
        self.plugins.register(TrimPlugin())
        self.plugins.register(LoggerPlugin())
        # self.plugins.register(UpperCasePlugin())  # uncomment to try

        # Register hooks
        @self.before_infer
        def sanitize(prompt: str) -> str:
            return prompt.replace("<", "").replace(">", "")  # basic XSS guard

        @self.after_infer
        def log_turn(prompt: str, response: str) -> str:
            print(f"  [Hook] Turn complete. Prompt len={len(prompt)}, Response len={len(response)}")
            return response

    def on_before_infer(self, prompt: str) -> str:
        print(f"  [Lifecycle] Pre-processing: '{prompt[:40]}...'")
        return prompt

    def infer(self, prompt: str, context: List[Dict[str, str]]) -> str:
        # ── PLUG YOUR MODEL IN HERE ──────────────────────────────────────
        # Example with OpenAI:
        #   import openai
        #   messages = context + [{"role": "user", "content": prompt}]
        #   resp = openai.ChatCompletion.create(model="gpt-4", messages=messages)
        #   return resp.choices[0].message.content
        #
        # Example with a local model (llama.cpp, Ollama, etc.):
        #   return ollama.chat(model="llama3", messages=...)["message"]["content"]
        #
        # For now, a placeholder:
        history_len = len(context)
        return (
            f"[Placeholder response] You said: '{prompt}'. "
            f"I have {history_len} messages in context. "
            f"Plug in your model to make me real!"
        )


# ─── Training Pipeline Example ───────────────────────────────────────────────

def run_training_example():
    print("\n── Training Pipeline Demo ──────────────────────────────")

    # Create a small dataset
    dataset = Dataset.from_pairs(
        inputs=["Hello", "How are you?", "What's 2+2?"],
        outputs=["Hi!", "I'm great!", "It's 4."],
    )
    print(f"Dataset: {dataset}")

    # Build a pipeline
    pipeline = TrainingPipeline(name="demo-pipeline")

    def preprocess(data, **kwargs):
        print(f"  Preprocessing {len(data)} samples...")
        return data

    def train(data, epochs=1, **kwargs):
        print(f"  'Training' for {epochs} epochs... (no real model, just demo)")
        return {"loss": 0.42, "samples": len(data)}

    def evaluate(results, **kwargs):
        print(f"  Evaluation results: {results}")
        return results

    pipeline.add_stage("preprocess", preprocess)
    pipeline.add_stage("train", train, config={"epochs": 3})
    pipeline.add_stage("evaluate", evaluate)

    print(pipeline.summary())
    pipeline.run(dataset.data)
    print("Pipeline complete!\n")


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_training_example()

    ai = MyFullAI(
        name="FullBot",
        config={
            "memory_short_term": 10,
            "memory_long_term": 500,
        }
    )

    print(f"\n── AI Info ─────────────────────────────────────────────")
    for k, v in ai.info().items():
        print(f"  {k}: {v}")

    # Programmatic usage
    print(f"\n── Programmatic Chat ───────────────────────────────────")
    r1 = ai.respond("Hello, what are you?")
    print(f"  AI: {r1}")

    # Save something important to long-term memory
    ai.memory.remember("The user's name is Alex.")

    r2 = ai.respond("Do you remember my name?")
    print(f"  AI: {r2}")

    # Interactive REPL
    print(f"\n── Starting Interactive Chat ───────────────────────────")
    chat = ChatInterface(ai=ai)
    chat.start()
