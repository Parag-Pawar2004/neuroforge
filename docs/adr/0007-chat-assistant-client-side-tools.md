# ADR 7: The chat Assistant executes tools in the client; planners are interchangeable

**Status:** accepted (v2.3)

## Context

Newcomers found four tabs (Studio, Guided, Research, Runs) a lot to learn before doing anything. We wanted one
conversational entry point that can build, check, train, research, solve and explain, with results that are richer than
text. Three constraints shaped it:

1. The zero-install browser demo has no server and no LLM, but must offer the same chat.
2. When Claude is available, it should plan freely (multi-step, tool use) without the server re-implementing every
   feature as an LLM tool.
3. An LLM must never be able to put an unchecked model in front of the user (ADR 4).

## Decision

* **Tools run in the browser** (`web/assistant.js`) and call the existing `/api/*` routes. The same executor renders the
  card and returns a compact JSON summary. On the server the routes run PyTorch; in the bundle `browser_backend.js`
  answers them from the JavaScript engine.
* **The planner is swappable.** `/api/chat` is a thin proxy that asks Claude for the next tool calls (Anthropic tool
  use, client-held conversation). Without a key, or if Claude fails, the offline planner (`web/agent.js`, pure and
  unit-tested under Node) produces the same tool-call shape.
* **One tool catalogue** (`neuroforge.assistant.tools.TOOLS`) is shipped to Claude and copied into `site/data.json`;
  a test checks they match.
* **Model edits are deterministic graph rewrites** (`NFAgent.editModel`), not LLM-written JSON, and every result is
  compiled before it is shown.

## Consequences

* The chat is identical in both deployments, and new tools are added in one place (executor + catalogue entry).
* Long jobs (training, research, PINNs) stream to the card over the existing WebSocket / in-browser event channels.
* The server never stores chats; the browser keeps them in local storage.
* The trade-off: tool results reach Claude only through the client, so a closed tab ends the agent loop. That suits
  an interactive studio; unattended agent runs remain the job of AutoResearch (ADR 6).
