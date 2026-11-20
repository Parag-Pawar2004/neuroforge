# ADR 5: Advanced ops are defined once, as source text ("preludes")

**Status:** accepted (v2.1)

## Context

Advanced ops (TransformerBlock, LSTM/GRU, ODEBlock, the graph layers, FourierFeatures, Sine) need a custom `nn.Module`.
That module has to exist in three places:

1. the in-app `GraphModule` that trains,
2. the generated `model.py`, which must be readable and must load the exported weights, and
3. the browser engine's code generator.

Writing it three times invites drift. The triple-equivalence test would catch numerical drift between 1 and 2, but not
cosmetic drift between 2 and 3, and every new op would need three edits.

## Decision

Each block is a string in `neuroforge/ops/preludes.py`. `load_class(name)` executes that exact string to make the class
used in the app. `generate_source` emits the strings of every block a graph uses, sorted by name. `site/build.py --refresh`
copies the strings into `site/data.json`, and the browser engine emits them from there. `OpSpec.prelude` names the block an
op needs.

The pre-existing `SelfAttention` moved to the same mechanism. Its generated code is byte-identical, so the old golden files
didn't change.

## Consequences

* Adding an advanced op means one prelude, one `register(...)` call in Python, and a shape/params/FLOPs rule in
  `web/engine.js`. The parity tests (`tests/test_web_engine.py`, including 150 random graphs that now draw from sequence,
  graph and sciml ops) fail until the JS rule matches.
* Prelude text must be lint-clean and self-contained (only `torch` and `nn`), because it is pasted into user-facing code.
  `test_generated_code_is_lint_clean_and_runs` enforces this for every example.
* Graph ops use the dense `[B, N, N]` adjacency form so shapes stay static and exportable. Large sparse graphs use
  `neuroforge.graphs`, whose layers share parameter names with the preludes and are tested to compute the same function.
