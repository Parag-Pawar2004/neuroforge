"""One Assistant turn with Claude tool use. The client executes the tools and sends the results back.

The conversation is kept in Anthropic's native message format by the client (``role`` + ``content`` blocks,
including ``tool_use`` / ``tool_result``). :func:`chat_turn` adds the system prompt, the live context (current
model, dataset, last run, mode) and the tool catalogue, calls Claude once and returns the assistant's text and
tool calls. Messages are validated and trimmed so a long chat cannot blow the context window.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from neuroforge.assistant.tools import SYSTEM_PROMPT, TOOL_NAMES, TOOLS

MAX_MESSAGES = 40
MAX_RESULT_CHARS = 6000
CreateFn = Callable[..., Any]


def llm_available() -> bool:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def _clip(text: str, n: int = MAX_RESULT_CHARS) -> str:
    return text if len(text) <= n else text[: n - 40] + f"\n… [{len(text) - n + 40} characters trimmed]"


def sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep well-formed user/assistant turns, clip large tool results, and trim to the last MAX_MESSAGES.

    The trimmed window always starts at a user message that is not a bare tool result, so every tool_result
    still follows its tool_use.
    """
    clean: list[dict[str, Any]] = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "assistant") or content in (None, "", []):
            continue
        if isinstance(content, str):
            clean.append({"role": role, "content": content})
            continue
        blocks: list[dict[str, Any]] = []
        for b in content:
            t = b.get("type")
            if t == "text" and b.get("text"):
                blocks.append({"type": "text", "text": str(b["text"])})
            elif t == "tool_use" and b.get("name") in TOOL_NAMES:
                blocks.append(
                    {"type": "tool_use", "id": str(b["id"]), "name": b["name"], "input": b.get("input") or {}}
                )
            elif t == "tool_result":
                c = b.get("content", "")
                c = c if isinstance(c, str) else json.dumps(c, default=str)
                blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": str(b["tool_use_id"]),
                        "content": _clip(c),
                        **({"is_error": True} if b.get("is_error") else {}),
                    }
                )
        if blocks:
            clean.append({"role": role, "content": blocks})

    def starts_cleanly(i: int) -> bool:
        m = clean[i]
        if m["role"] != "user":
            return False
        c = m["content"]
        return isinstance(c, str) or not all(b["type"] == "tool_result" for b in c)

    lo = max(0, len(clean) - MAX_MESSAGES)
    start = lo
    while start < len(clean) and not starts_cleanly(start):
        start += 1
    if start < len(clean):
        return clean[start:]
    # one user request followed by a long tool chain: keep that request, then resume at an assistant turn
    first_user = next((i for i in range(len(clean)) if starts_cleanly(i)), None)
    resume = next((i for i in range(lo, len(clean)) if clean[i]["role"] == "assistant"), None)
    if first_user is None or resume is None:
        return []
    return [clean[first_user]] + clean[max(resume, first_user + 1) :]


def system_prompt(context: dict[str, Any]) -> str:
    ctx = json.dumps(context, default=str, indent=1)
    return SYSTEM_PROMPT + "\nCurrent workspace context (JSON):\n" + _clip(ctx, 8000)


def chat_turn(
    messages: list[dict[str, Any]],
    context: dict[str, Any],
    create: CreateFn | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Ask Claude for the next step. ``create`` defaults to ``anthropic.Anthropic().messages.create``."""
    msgs = sanitize_messages(messages)
    if not msgs:
        raise ValueError("no user message to answer")
    call: Any = create
    if call is None:
        import anthropic

        call = anthropic.Anthropic().messages.create
    resp: Any = call(
        model=model or os.environ.get("NEUROFORGE_LLM_MODEL", "claude-sonnet-5-5"),
        max_tokens=2000,
        system=system_prompt(context),
        tools=TOOLS,
        messages=msgs,
    )
    text, calls, content = [], [], []
    block: Any
    for block in resp.content:
        btype = getattr(block, "type", None)
        if btype == "text":
            text.append(block.text)
            content.append({"type": "text", "text": block.text})
        elif btype == "tool_use":
            calls.append({"id": block.id, "name": block.name, "input": dict(block.input or {})})
            content.append(
                {"type": "tool_use", "id": block.id, "name": block.name, "input": dict(block.input or {})}
            )
    return {
        "text": "\n\n".join(t for t in text if t.strip()),
        "tool_calls": calls,
        "content": content,  # append to the conversation as the assistant message
        "stop_reason": getattr(resp, "stop_reason", None),
        "model": getattr(resp, "model", None),
    }
