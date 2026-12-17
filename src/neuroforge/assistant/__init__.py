"""The NeuroForge Assistant: a chat interface that drives the compiler, trainer, research agents and science solvers."""

from neuroforge.assistant.llm import chat_turn, llm_available, sanitize_messages
from neuroforge.assistant.science import PROBLEMS as SCIENCE_PROBLEMS
from neuroforge.assistant.science import run_science
from neuroforge.assistant.tools import SYSTEM_PROMPT, TOOL_NAMES, TOOLS

__all__ = [
    "SCIENCE_PROBLEMS",
    "SYSTEM_PROMPT",
    "TOOLS",
    "TOOL_NAMES",
    "chat_turn",
    "llm_available",
    "run_science",
    "sanitize_messages",
]
