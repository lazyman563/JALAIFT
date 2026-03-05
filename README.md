# JALAIFT 🤖

**Just An Little AI For Training**

> A lightweight, model-agnostic AI base framework.  
> **You bring the model. JALAIFT handles the rest.**

---

## What Is JALAIFT?

JALAIFT is **not a model**. It's the skeleton you build your AI on top of.

It gives you:
- ✅ Memory system (short-term context + long-term store)
- ✅ Plugin architecture (preprocessing & postprocessing)
- ✅ Customizable training pipeline
- ✅ Ready-to-use chat interface (terminal REPL + programmatic API)
- ✅ Lifecycle hooks (before/after inference)
- ✅ Zero hard dependencies

JALAIFT is the plumbing. Your model is the water.

---

## Quickstart

```bash
pip install jalaift  # or: pip install -e . (from source)
```

```python
from jalaift import JALAIFTBase, ChatInterface

class MyAI(JALAIFTBase):
    def infer(self, prompt, context):
        # Plug in YOUR model here (OpenAI, Ollama, HuggingFace, etc.)
        return my_model.generate(prompt, context)

ai = MyAI(name="MyFirstAI")
ai.chat("Hello!")  # → done.
```

That's it. **5 lines** to get a full AI with memory, plugins, and chat.

---

## Architecture

```
JALAIFT
├── core/
│   ├── base.py          ← JALAIFTBase (inherit this)
│   └── engine.py        ← Pipeline orchestrator + middleware
│
├── memory/
│   └── memory_manager.py ← Short-term (sliding window) + Long-term store
│
├── training/
│   └── pipeline.py      ← Dataset + composable training stages
│
├── plugins/
│   └── plugin_manager.py ← Input/output plugin system + built-ins
│
└── chat/
    └── chat_interface.py ← Terminal REPL + programmatic API + sessions
```

---

## The Only Required Method

Inherit `JALAIFTBase` and implement one method:

```python
class MyAI(JALAIFTBase):
    def infer(self, prompt: str, context: list) -> str:
        """
        prompt  : the user's current message (already preprocessed)
        context : recent conversation history [{"role": ..., "content": ...}]
        returns : your model's response string
        """
        ...
```

Everything else is optional and already works.

---

## Memory System

```python
# Short-term: automatic sliding context window
ai.memory.add("user", "What's the capital of France?")
ai.memory.add("assistant", "Paris.")
context = ai.memory.get_context()  # → list of dicts

# Long-term: explicit important facts
ai.memory.remember("User prefers short answers.")

# Export / restore
snapshot = ai.memory.export()
ai.memory.load(snapshot)

# Clear
ai.memory.clear()      # short-term only
ai.memory.clear_all()  # both layers
```

**Plug in any backend** (Redis, SQLite, ChromaDB, Pinecone...):

```python
from jalaift.memory import LongTermStore

class RedisStore(LongTermStore):
    def save(self, entry): ...
    def search(self, query, top_k=5): ...

ai = MyAI(config={"long_term_backend": RedisStore()})
```

---

## Plugin System

```python
from jalaift.plugins import JALAIFTPlugin, TrimPlugin, LoggerPlugin

# Use built-ins
ai.plugins.register(TrimPlugin())
ai.plugins.register(LoggerPlugin())

# Or build your own
class EmojiPlugin(JALAIFTPlugin):
    name = "emoji"
    plugin_type = "output"  # runs on responses
    priority = 100

    def process(self, text: str) -> str:
        return text + " 🤖"

ai.plugins.register(EmojiPlugin())
```

**Built-in plugins:**

| Plugin | Type | What it does |
|---|---|---|
| `TrimPlugin` | input | Strips whitespace |
| `LoggerPlugin` | both | Logs messages |
| `LengthLimitPlugin` | input | Truncates long prompts |
| `ProfanityGuardPlugin` | both | Word replacement filter |
| `JSONFormatterPlugin` | output | Pretty-prints JSON |
| `TimestampPlugin` | output | Appends timestamp |

---

## Training Pipeline

```python
from jalaift import TrainingPipeline
from jalaift.training.pipeline import Dataset

# Load data
dataset = Dataset.from_jsonl("data/train.jsonl")
# or:
dataset = Dataset.from_pairs(inputs=[...], outputs=[...])

# Split
train, val, test = dataset.split(0.8, 0.1, 0.1)

# Define pipeline
pipeline = TrainingPipeline(name="my-run")
pipeline.add_stage("preprocess", my_preprocess_fn)
pipeline.add_stage("train",      my_train_fn,  config={"epochs": 5})
pipeline.add_stage("evaluate",   my_eval_fn)

# Run
pipeline.run(train.data)
```

---

## Lifecycle Hooks

```python
class MyAI(JALAIFTBase):

    def on_init(self):
        # Runs once on startup
        self.plugins.register(TrimPlugin())

    def on_before_infer(self, prompt: str) -> str:
        # Modify prompt before inference
        return prompt.lower()

    def on_after_infer(self, prompt: str, response: str) -> str:
        # Modify response after inference
        return response.strip()

    def on_error(self, error: Exception, prompt: str) -> str:
        # Handle inference errors gracefully
        return "Sorry, something went wrong."
```

**Or register hooks dynamically:**

```python
@ai.before_infer
def guard(prompt):
    return prompt.replace("bad word", "***")

@ai.after_infer
def log_turn(prompt, response):
    save_to_db(prompt, response)
    return response
```

---

## Chat Interface

```python
from jalaift import ChatInterface

chat = ChatInterface(ai=my_ai, system_prompt="You are helpful.")

# Programmatic
response = chat.send("Hello!")
responses = chat.multi_turn(["Hi", "What's your name?", "Bye"])

# Interactive terminal REPL
chat.start()
```

**REPL commands:**

| Command | Action |
|---|---|
| `/help` | Show available commands |
| `/info` | Show AI info & stats |
| `/memory` | Show memory summary |
| `/reset` | Clear memory |
| `/save [file]` | Save session to JSON |
| `/quit` | Exit |

---

## Configuration

```python
ai = MyAI(
    name="MyBot",
    config={
        "memory_short_term": 20,    # context window size
        "memory_long_term": 1000,   # long-term store max entries
    }
)
```

---

## Engine Middleware

For advanced use cases, use the Engine directly:

```python
from jalaift import Engine

engine = Engine()

@engine.use
def rate_limit(prompt, next_fn):
    time.sleep(0.1)  # throttle
    return next_fn(prompt)

result = engine.run("Hello", infer_fn=my_model)
print(engine.get_metrics())
```

---

## Zero Dependencies

JALAIFT has **no required dependencies**. The core runs on pure Python 3.8+.

You add what you need:
- `openai` for GPT models
- `ollama` for local models
- `torch` / `transformers` for HuggingFace
- `redis` / `chromadb` for advanced memory backends
- `pytest` for testing your AI

---

## Philosophy

1. **Model-agnostic** — JALAIFT doesn't care what model you use.  
2. **No magic** — Everything is explicit and overridable.  
3. **Composable** — Add only what you need.  
4. **Lightweight** — Zero deps, fast startup, tiny footprint.  
5. **Yours** — It's a base. Fork it, extend it, own it.

---

## License

MIT — do whatever you want with it.

---

*JALAIFT — The AI framework that stays out of your way.*
