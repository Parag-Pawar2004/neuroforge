# ADR 4: The compiler is the guardrail for LLM output

**Status:** accepted

**Context.** An LLM can describe an architecture in JSON, but it will sometimes produce graphs that do not
type-check.

**Decision.** The copilot asks for a graph *or a patch* in the IR schema. Every proposal goes through
`compile_graph`; only proposals that compile are shown. Invalid ones are returned to the model with the rendered
diagnostics for up to three retries. An offline rule-based copilot implements the same protocol, so the feature and
its tests work with no API key.

**Consequences.** The LLM can be wrong without the user ever seeing a broken graph; failures are explicit
(`ok=False`, with the log). Quality depends on the model, safety does not.
