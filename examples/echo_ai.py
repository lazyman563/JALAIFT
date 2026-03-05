"""
examples/echo_ai.py
--------------------
The simplest possible JALAIFT AI: EchoAI.

It just echoes back what you say (reversed).
This shows the MINIMUM code needed to build a JALAIFT AI.
Only 5 lines of real code required!

Run:
    python examples/echo_ai.py
"""

import sys
sys.path.insert(0, "..")

from jalaift import JALAIFTBase, ChatInterface
from typing import Dict, List


class EchoAI(JALAIFTBase):
    """
    Minimal JALAIFT AI example.
    Replace the body of `infer()` with your model call.
    """

    def infer(self, prompt: str, context: List[Dict[str, str]]) -> str:
        # YOUR MODEL GOES HERE.
        # For now: just reverse the input.
        return f"Echo: {prompt[::-1]}"


if __name__ == "__main__":
    ai = EchoAI(name="EchoBot")
    chat = ChatInterface(ai=ai, system_prompt="I echo everything backwards.")
    chat.start()
