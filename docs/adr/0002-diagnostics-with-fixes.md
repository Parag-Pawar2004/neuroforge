# ADR 2: Diagnostics with an approved fix, not silent auto-repair

**Status:** accepted

**Context.** Silently inserting projection adapters when shapes mismatch changes the user's model behind their
back: the architecture they see is no longer the one that trains.

**Decision.** The compiler reports `error[NF0203]` with the exact edge and shapes, and attaches a *fix*: a list of
atomic patch operations rendered as a graph diff (`+ node x_proj = Conv2D(...)`). `apply_fix` returns a new graph;
the original is never mutated. The UI shows the diff and an *Apply fix* button.

**Consequences.** One extra click, but the user always knows what changed. The same `Fix` type is reused by the
copilot's patch format, so LLM edits and compiler fixes share one audited code path.
