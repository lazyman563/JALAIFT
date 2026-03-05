"""
jalaift/plugins/plugin_manager.py
----------------------------------
PluginManager — The extensibility core of JALAIFT.

Plugins are small, self-contained units that process either:
- INPUT  (the user's prompt before it reaches inference)
- OUTPUT (the model's response before it reaches the user)

Built-in plugins included:
- TrimPlugin         — strips whitespace
- LoggerPlugin       — logs every message
- LengthLimitPlugin  — truncates long prompts
- ProfanityGuardPlugin — simple word filter
- JSONFormatterPlugin — tries to pretty-print JSON responses

Creating your own plugin is trivial — just subclass JALAIFTPlugin.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Type
import logging

logger = logging.getLogger("jalaift.plugins")


# ------------------------------------------------------------------ #
#  BASE PLUGIN                                                         #
# ------------------------------------------------------------------ #

class JALAIFTPlugin(ABC):
    """
    Base class for all JALAIFT plugins.

    Attributes
    ----------
    name : str
        Unique plugin identifier.
    plugin_type : str
        'input' — runs on the prompt before inference.
        'output' — runs on the response after inference.
        'both'   — runs on both.
    priority : int
        Lower = runs first. Default 100.
    enabled : bool
        Toggle without unregistering.

    Example
    -------
    >>> class EmojiPlugin(JALAIFTPlugin):
    ...     name = "emoji_suffix"
    ...     plugin_type = "output"
    ...
    ...     def process(self, text: str) -> str:
    ...         return text + " 🤖"
    """

    name: str = "unnamed_plugin"
    plugin_type: str = "output"  # 'input', 'output', or 'both'
    priority: int = 100
    enabled: bool = True

    @abstractmethod
    def process(self, text: str) -> str:
        """Transform the text. Must return a string."""
        ...

    def __repr__(self) -> str:
        return f"<Plugin '{self.name}' type={self.plugin_type} priority={self.priority}>"


# ------------------------------------------------------------------ #
#  PLUGIN MANAGER                                                      #
# ------------------------------------------------------------------ #

class PluginManager:
    """
    Manages registration and execution of JALAIFT plugins.

    Example
    -------
    >>> pm = PluginManager()
    >>> pm.register(TrimPlugin())
    >>> pm.register(LoggerPlugin())
    >>> clean_prompt = pm.run_input_plugins("  hello  ")
    """

    def __init__(self):
        self._plugins: Dict[str, JALAIFTPlugin] = {}

    def register(self, plugin: JALAIFTPlugin) -> "PluginManager":
        """Register a plugin instance."""
        if plugin.name in self._plugins:
            logger.warning(f"[Plugins] Overwriting existing plugin '{plugin.name}'.")
        self._plugins[plugin.name] = plugin
        logger.info(f"[Plugins] Registered: {plugin}")
        return self

    def unregister(self, name: str) -> None:
        """Remove a plugin by name."""
        if name in self._plugins:
            del self._plugins[name]
            logger.info(f"[Plugins] Unregistered: '{name}'")

    def enable(self, name: str) -> None:
        self._plugins[name].enabled = True

    def disable(self, name: str) -> None:
        self._plugins[name].enabled = False

    def list_plugins(self) -> List[str]:
        return [
            f"{p.name}({'on' if p.enabled else 'off'})"
            for p in sorted(self._plugins.values(), key=lambda x: x.priority)
        ]

    def run_input_plugins(self, text: str) -> str:
        """Run all input (and 'both') plugins on the prompt."""
        return self._run("input", text)

    def run_output_plugins(self, text: str) -> str:
        """Run all output (and 'both') plugins on the response."""
        return self._run("output", text)

    def _run(self, stage: str, text: str) -> str:
        plugins = sorted(
            [
                p for p in self._plugins.values()
                if p.enabled and (p.plugin_type == stage or p.plugin_type == "both")
            ],
            key=lambda p: p.priority,
        )
        for plugin in plugins:
            try:
                text = plugin.process(text)
            except Exception as e:
                logger.error(f"[Plugins] Plugin '{plugin.name}' failed: {e}")
        return text


# ------------------------------------------------------------------ #
#  BUILT-IN PLUGINS                                                    #
# ------------------------------------------------------------------ #

class TrimPlugin(JALAIFTPlugin):
    """Strips leading/trailing whitespace from prompts."""
    name = "trim"
    plugin_type = "input"
    priority = 1

    def process(self, text: str) -> str:
        return text.strip()


class LoggerPlugin(JALAIFTPlugin):
    """Logs every message that passes through."""
    name = "logger"
    plugin_type = "both"
    priority = 999  # last

    def process(self, text: str) -> str:
        logger.debug(f"[LoggerPlugin] → {text[:80]}{'...' if len(text) > 80 else ''}")
        return text


class LengthLimitPlugin(JALAIFTPlugin):
    """Truncates prompts that are too long."""
    name = "length_limit"
    plugin_type = "input"
    priority = 10

    def __init__(self, max_chars: int = 2000):
        self.max_chars = max_chars

    def process(self, text: str) -> str:
        if len(text) > self.max_chars:
            logger.warning(f"[LengthLimit] Prompt truncated from {len(text)} to {self.max_chars} chars.")
            return text[:self.max_chars] + "... [truncated]"
        return text


class ProfanityGuardPlugin(JALAIFTPlugin):
    """Replaces flagged words. Customize the word list."""
    name = "profanity_guard"
    plugin_type = "both"
    priority = 50

    def __init__(self, word_list: Optional[List[str]] = None, replacement: str = "***"):
        self.word_list = word_list or []
        self.replacement = replacement

    def process(self, text: str) -> str:
        for word in self.word_list:
            text = text.replace(word, self.replacement)
        return text


class JSONFormatterPlugin(JALAIFTPlugin):
    """Pretty-prints JSON if the response is valid JSON."""
    name = "json_formatter"
    plugin_type = "output"
    priority = 200

    def process(self, text: str) -> str:
        import json
        stripped = text.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                return json.dumps(parsed, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                pass
        return text


class TimestampPlugin(JALAIFTPlugin):
    """Appends a timestamp to every response (useful for logging UIs)."""
    name = "timestamp"
    plugin_type = "output"
    priority = 990

    def process(self, text: str) -> str:
        import datetime
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        return f"{text}\n\n_[{ts}]_"
