# ADR 1: Infer shapes on the meta device, not with dummy tensors

**Status:** accepted

**Context.** The first design ran a real zero tensor of shape `(2, ...)` through the model to find shapes.
That allocates real memory and compute for large graphs and fails on ops that need real data.

**Decision.** Build each node's module under `torch.device("meta")` and propagate meta tensors in topological
order. Keep a hand-written `infer()` per op: it produces the friendly NF02xx diagnostics before PyTorch's own
error messages, and is the fallback for ops that are not meta-compatible. The batch dimension stays symbolic
(`B`) in every reported shape.

**Consequences.** A 1B-parameter graph checks instantly. Two implementations per op must agree, so a contract
test checks every registered op and the compiler emits `NF0290` if they diverge at runtime. A 100-node graph
compiles in single-digit milliseconds (tested against a 200 ms budget).
