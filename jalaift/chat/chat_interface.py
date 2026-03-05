"""
jalaift/chat/chat_interface.py
-------------------------------
ChatInterface — Ready-to-use conversation layer for any JALAIFTBase AI.

Provides:
- Interactive terminal REPL (run `ai.chat.start()`)
- Programmatic single-turn and multi-turn chat
- Session management (save/load/export)
- Streaming support hook (plug in your streaming model)
- Webhook-style message handlers

Usage
-----
>>> from jalaift import ChatInterface
>>> chat = ChatInterface(ai=my_ai)
>>> chat.start()   # launches interactive terminal session
"""

from typing import Any, Callable, Dict, List, Optional
import json
import time
import logging

logger = logging.getLogger("jalaift.chat")


class Session:
    """A single conversation session."""

    def __init__(self, session_id: Optional[str] = None):
        import uuid
        self.session_id = session_id or str(uuid.uuid4())[:8]
        self.started_at = time.time()
        self.turns: List[Dict[str, Any]] = []

    def record(self, role: str, content: str) -> None:
        self.turns.append({
            "role": role,
            "content": content,
            "timestamp": time.time(),
        })

    def export(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "started_at": self.started_at,
            "turns": self.turns,
        }

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.export(), f, indent=2)
        logger.info(f"[Chat] Session saved to {path}")

    @classmethod
    def load(cls, path: str) -> "Session":
        with open(path) as f:
            data = json.load(f)
        session = cls(session_id=data.get("session_id"))
        session.turns = data.get("turns", [])
        return session

    def __len__(self) -> int:
        return len(self.turns)


class ChatInterface:
    """
    A full-featured chat interface for any JALAIFTBase AI.

    Parameters
    ----------
    ai : JALAIFTBase
        Your AI instance.
    system_prompt : str, optional
        A system message shown at the start of each session.
    on_message : callable, optional
        Hook called with (user_msg, ai_response) on each turn.

    Example
    -------
    >>> chat = ChatInterface(ai=my_ai, system_prompt="You are helpful.")
    >>> response = chat.send("Hello!")
    >>> chat.start()  # interactive REPL
    """

    # Commands available in the REPL
    COMMANDS = {
        "/quit":   "Exit the chat",
        "/reset":  "Clear memory and start fresh",
        "/info":   "Show AI info",
        "/save":   "Save session to file",
        "/memory": "Show memory summary",
        "/help":   "Show this help",
    }

    def __init__(
        self,
        ai,  # JALAIFTBase — avoid circular import by not type-hinting
        system_prompt: Optional[str] = None,
        on_message: Optional[Callable[[str, str], None]] = None,
    ):
        self.ai = ai
        self.system_prompt = system_prompt
        self.on_message = on_message
        self.session = Session()
        self._message_handlers: List[Callable] = []

    # ------------------------------------------------------------------ #
    #  PROGRAMMATIC API                                                    #
    # ------------------------------------------------------------------ #

    def send(self, message: str) -> str:
        """
        Send a message and get a response.

        Parameters
        ----------
        message : str
            The user's message.

        Returns
        -------
        str
            The AI's response.
        """
        self.session.record("user", message)
        response = self.ai.respond(message)
        self.session.record("assistant", response)

        if self.on_message:
            self.on_message(message, response)

        for handler in self._message_handlers:
            handler(message, response)

        return response

    def multi_turn(self, messages: List[str]) -> List[str]:
        """Send multiple messages in sequence. Returns list of responses."""
        return [self.send(msg) for msg in messages]

    def add_handler(self, fn: Callable[[str, str], None]) -> None:
        """Register a handler called on every (user_msg, ai_response) pair."""
        self._message_handlers.append(fn)

    # ------------------------------------------------------------------ #
    #  TERMINAL REPL                                                       #
    # ------------------------------------------------------------------ #

    def start(self, show_banner: bool = True) -> None:
        """
        Launch an interactive terminal chat session.
        Type /help to see available commands.
        """
        if show_banner:
            self._print_banner()

        if self.system_prompt:
            print(f"\n  System: {self.system_prompt}\n")

        print(f"  Type /help for commands. Ctrl+C or /quit to exit.\n")
        print("─" * 60)

        while True:
            try:
                user_input = input("\n  You › ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n\n  [JALAIFT] Session ended.")
                break

            if not user_input:
                continue

            # Handle commands
            if user_input.startswith("/"):
                should_continue = self._handle_command(user_input)
                if not should_continue:
                    break
                continue

            # Normal message
            try:
                response = self.send(user_input)
                print(f"\n  {self.ai.name} › {response}")
            except Exception as e:
                print(f"\n  [Error] {e}")

    def _handle_command(self, cmd: str) -> bool:
        """Handle REPL commands. Returns False to quit."""
        parts = cmd.split(maxsplit=1)
        command = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if command == "/quit":
            print("\n  [JALAIFT] Goodbye!")
            return False

        elif command == "/reset":
            self.ai.reset()
            self.session = Session()
            print("  [JALAIFT] Memory cleared. Fresh start!")

        elif command == "/info":
            info = self.ai.info()
            for k, v in info.items():
                print(f"  {k}: {v}")

        elif command == "/memory":
            print(f"  Memory: {self.ai.memory.summary()}")

        elif command == "/save":
            path = arg or f"session_{self.session.session_id}.json"
            self.session.save(path)
            print(f"  Saved to {path}")

        elif command == "/help":
            print("\n  Available commands:")
            for cmd_name, desc in self.COMMANDS.items():
                print(f"    {cmd_name:<12} {desc}")

        else:
            print(f"  Unknown command. Type /help for options.")

        return True

    def _print_banner(self) -> None:
        print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║    ░░░   ██╗ █████╗ ██╗      █████╗ ██╗███████╗████████╗   ║
║   ░░░░   ██║██╔══██╗██║     ██╔══██╗██║██╔════╝╚══██╔══╝   ║
║  ░░░░░   ██║███████║██║     ███████║██║█████╗     ██║       ║
║   ░░░░   ██║██╔══██║██║     ██╔══██║██║██╔══╝     ██║       ║
║    ░░░   ╚█████╔╝██║  ██║███████╗██║  ██║██║██║        ██║       ║
║          ╚════╝ ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝        ╚═╝       ║
║                                                              ║
║         Just An Little AI For Training  v0.1.0              ║
║         Bring your model. We handle the rest.               ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
        """)

    # ------------------------------------------------------------------ #
    #  SESSION MANAGEMENT                                                  #
    # ------------------------------------------------------------------ #

    def export_session(self) -> Dict[str, Any]:
        return self.session.export()

    def save_session(self, path: str) -> None:
        self.session.save(path)

    def new_session(self) -> None:
        """Start a fresh session without clearing AI memory."""
        self.session = Session()
