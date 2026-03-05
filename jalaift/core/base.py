"""
jalaift/core/base.py
--------------------
JALAIFTBase — The abstract skeleton every JALAIFT AI inherits from.

This is NOT a model. This is the STRUCTURE.
You bring your own model; JALAIFT wires everything together.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import logging
import time

from jalaift.memory.memory_manager import MemoryManager
from jalaift.plugins.plugin_manager import PluginManager

logger = logging.getLogger("jalaift.core")


class JALAIFTBase(ABC):
    """
    The base class for any JALAIFT-powered AI.

    Inherit this, implement `infer()`, and you have a full AI system
    with memory, plugins, training pipeline hooks, and a chat interface
    ready to go.

    Example
    -------
    >>> class MyAI(JALAIFTBase):
    ...     def infer(self, prompt: str, context: List[Dict]) -> str:
    ...         # plug in YOUR model here
    ...         return my_llm.generate(prompt, context)
    ...
    >>> ai = MyAI(name="MyFirstAI")
    >>> ai.chat("Hello!")
    """

    def __init__(
        self,
        name: str = "JALAIFT-AI",
        config: Optional[Dict[str, Any]] = None,
    ):
        self.name = name
        self.config = config or {}
        self.created_at = time.time()

        # Core subsystems — auto-initialized
        self.memory = MemoryManager(
            max_short_term=self.config.get("memory_short_term", 20),
            max_long_term=self.config.get("memory_long_term", 1000),
        )
        self.plugins = PluginManager()

        # Lifecycle hooks storage
        self._before_infer_hooks: List[callable] = []
        self._after_infer_hooks: List[callable] = []

        logger.info(f"[JALAIFT] '{self.name}' initialized.")
        self.on_init()

    # ------------------------------------------------------------------ #
    #  ABSTRACT — YOU MUST IMPLEMENT THIS                                  #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def infer(self, prompt: str, context: List[Dict[str, str]]) -> str:
        """
        The only method you MUST implement.

        Parameters
        ----------
        prompt : str
            The current user message.
        context : list of dict
            Recent conversation history from memory.
            Each dict has keys: 'role' ('user'|'assistant') and 'content'.

        Returns
        -------
        str
            Your model's response.
        """
        ...

    # ------------------------------------------------------------------ #
    #  LIFECYCLE HOOKS — OVERRIDE AS NEEDED                                #
    # ------------------------------------------------------------------ #

    def on_init(self) -> None:
        """Called once after __init__. Override to run setup logic."""
        pass

    def on_before_infer(self, prompt: str) -> str:
        """
        Called before inference. Can modify/sanitize the prompt.
        Override to add preprocessing (e.g., injection guard, trim).
        """
        return prompt

    def on_after_infer(self, prompt: str, response: str) -> str:
        """
        Called after inference. Can modify the response.
        Override to add postprocessing (e.g., filtering, formatting).
        """
        return response

    def on_error(self, error: Exception, prompt: str) -> str:
        """Called when infer() raises. Override to handle gracefully."""
        logger.error(f"[JALAIFT] Inference error: {error}")
        return f"[Error] Something went wrong: {str(error)}"

    # ------------------------------------------------------------------ #
    #  CORE PIPELINE                                                       #
    # ------------------------------------------------------------------ #

    def respond(self, prompt: str) -> str:
        """
        Full pipeline: hooks → plugins → memory → infer → memory → hooks.
        This is what ChatInterface calls. You can also call it directly.
        """
        # 1. Run registered before-hooks
        for hook in self._before_infer_hooks:
            prompt = hook(prompt)

        # 2. Lifecycle hook (override-friendly)
        prompt = self.on_before_infer(prompt)

        # 3. Run input plugins (preprocessors)
        prompt = self.plugins.run_input_plugins(prompt)

        # 4. Retrieve context from memory
        context = self.memory.get_context()

        # 5. Inference — your model does the work here
        try:
            response = self.infer(prompt, context)
        except Exception as e:
            response = self.on_error(e, prompt)

        # 6. Run output plugins (postprocessors)
        response = self.plugins.run_output_plugins(response)

        # 7. Lifecycle hook (override-friendly)
        response = self.on_after_infer(prompt, response)

        # 8. Run registered after-hooks
        for hook in self._after_infer_hooks:
            response = hook(prompt, response)

        # 9. Save to memory
        self.memory.add("user", prompt)
        self.memory.add("assistant", response)

        return response

    # ------------------------------------------------------------------ #
    #  HOOKS REGISTRATION API                                              #
    # ------------------------------------------------------------------ #

    def before_infer(self, fn: callable):
        """Register a function to run on the prompt before inference."""
        self._before_infer_hooks.append(fn)
        return fn  # allows use as decorator

    def after_infer(self, fn: callable):
        """Register a function to run on the response after inference."""
        self._after_infer_hooks.append(fn)
        return fn

    # ------------------------------------------------------------------ #
    #  UTILITIES                                                           #
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        """Clear memory and reset state. Useful between sessions."""
        self.memory.clear()
        logger.info(f"[JALAIFT] '{self.name}' memory cleared.")

    def info(self) -> Dict[str, Any]:
        """Return metadata about this AI instance."""
        return {
            "name": self.name,
            "version": "0.1.0",
            "config": self.config,
            "memory_short_term_size": len(self.memory.short_term),
            "memory_long_term_size": len(self.memory.long_term),
            "plugins_loaded": self.plugins.list_plugins(),
            "uptime_seconds": round(time.time() - self.created_at, 2),
        }

    def __repr__(self) -> str:
        return f"<JALAIFTBase name='{self.name}' plugins={len(self.plugins.list_plugins())}>"
