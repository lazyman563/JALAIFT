"""
jalaift/memory/memory_manager.py
---------------------------------
MemoryManager — Dual-layer memory system for JALAIFT AIs.

Short-term : sliding window of recent messages (fast, in-RAM)
Long-term  : persistent store of important facts/summaries (pluggable backend)

You can replace the long-term backend with Redis, SQLite, a vector DB —
just subclass LongTermStore and pass it in.
"""

from typing import Any, Dict, List, Optional
import time
import json
import logging

logger = logging.getLogger("jalaift.memory")


# ------------------------------------------------------------------ #
#  LONG-TERM STORE INTERFACE                                           #
# ------------------------------------------------------------------ #

class LongTermStore:
    """
    Base class for long-term memory backends.
    Default implementation: in-memory dict (not persistent across restarts).
    Subclass this and override to use Redis, SQLite, ChromaDB, etc.
    """

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._store: List[Dict[str, Any]] = []

    def save(self, entry: Dict[str, Any]) -> None:
        if len(self._store) >= self.max_size:
            self._store.pop(0)  # evict oldest
        self._store.append(entry)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Basic keyword search. Override with semantic search (embeddings)
        when you plug in a vector database.
        """
        query_lower = query.lower()
        scored = [
            (entry, sum(w in entry.get("content", "").lower() for w in query_lower.split()))
            for entry in self._store
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [e for e, score in scored[:top_k] if score > 0]

    def all(self) -> List[Dict[str, Any]]:
        return list(self._store)

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


# ------------------------------------------------------------------ #
#  MEMORY MANAGER                                                      #
# ------------------------------------------------------------------ #

class MemoryManager:
    """
    Dual-layer memory: short-term (sliding window) + long-term (store).

    Parameters
    ----------
    max_short_term : int
        Max number of messages in the sliding context window.
    max_long_term : int
        Max entries in the long-term store.
    long_term_backend : LongTermStore, optional
        Plug in your own backend (Redis, SQLite, vector DB...).

    Example
    -------
    >>> mem = MemoryManager(max_short_term=10)
    >>> mem.add("user", "What is 2+2?")
    >>> mem.add("assistant", "It's 4.")
    >>> mem.get_context()
    [{'role': 'user', 'content': 'What is 2+2?'}, ...]
    """

    def __init__(
        self,
        max_short_term: int = 20,
        max_long_term: int = 1000,
        long_term_backend: Optional[LongTermStore] = None,
    ):
        self.max_short_term = max_short_term
        self.short_term: List[Dict[str, str]] = []
        self.long_term: LongTermStore = long_term_backend or LongTermStore(max_long_term)

    def add(self, role: str, content: str, important: bool = False) -> None:
        """
        Add a message to short-term memory.
        If important=True, also saves to long-term.

        Parameters
        ----------
        role : str
            'user' or 'assistant'
        content : str
            The message content.
        important : bool
            Flag to persist this to long-term memory.
        """
        entry = {
            "role": role,
            "content": content,
            "timestamp": time.time(),
        }

        # Short-term: sliding window
        self.short_term.append(entry)
        if len(self.short_term) > self.max_short_term:
            evicted = self.short_term.pop(0)
            # Auto-promote evicted assistant messages to long-term
            if evicted["role"] == "assistant":
                self.long_term.save(evicted)

        # Explicit long-term save
        if important:
            self.long_term.save(entry)

        logger.debug(f"[Memory] Added [{role}]: {content[:60]}...")

    def get_context(self, include_long_term_hits: Optional[str] = None) -> List[Dict[str, str]]:
        """
        Returns the current context window for inference.

        Parameters
        ----------
        include_long_term_hits : str, optional
            If provided, searches long-term memory and prepends relevant entries.

        Returns
        -------
        list of dict
            [{'role': ..., 'content': ...}, ...]
        """
        context = []

        # Optionally inject relevant long-term memories
        if include_long_term_hits:
            hits = self.long_term.search(include_long_term_hits, top_k=3)
            for hit in hits:
                context.append({
                    "role": hit["role"],
                    "content": f"[Long-term memory] {hit['content']}",
                })

        # Add short-term window
        context.extend([
            {"role": m["role"], "content": m["content"]}
            for m in self.short_term
        ])

        return context

    def remember(self, content: str, role: str = "assistant") -> None:
        """Explicitly save something important to long-term memory."""
        self.long_term.save({
            "role": role,
            "content": content,
            "timestamp": time.time(),
        })
        logger.info(f"[Memory] Saved to long-term: {content[:60]}...")

    def forget_last(self, n: int = 1) -> None:
        """Remove the last N messages from short-term memory."""
        for _ in range(min(n, len(self.short_term))):
            self.short_term.pop()

    def clear(self) -> None:
        """Wipe short-term memory. Long-term is preserved."""
        self.short_term.clear()
        logger.info("[Memory] Short-term memory cleared.")

    def clear_all(self) -> None:
        """Wipe BOTH short-term and long-term memory."""
        self.short_term.clear()
        self.long_term.clear()
        logger.info("[Memory] All memory cleared.")

    def export(self) -> Dict[str, Any]:
        """Export memory state as a serializable dict."""
        return {
            "short_term": self.short_term,
            "long_term": self.long_term.all(),
        }

    def load(self, data: Dict[str, Any]) -> None:
        """Restore memory from an exported dict."""
        self.short_term = data.get("short_term", [])
        for entry in data.get("long_term", []):
            self.long_term.save(entry)
        logger.info("[Memory] Memory restored from export.")

    def summary(self) -> str:
        return (
            f"Short-term: {len(self.short_term)}/{self.max_short_term} | "
            f"Long-term: {len(self.long_term)}/{self.long_term.max_size}"
        )
