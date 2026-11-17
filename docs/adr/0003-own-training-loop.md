# ADR 3: Own the training loop; measure update ratios, not output gradients

**Status:** accepted

**Context.** Backward hooks with fixed thresholds measure output gradients, break under mixed precision unless
gradients are unscaled first, and raise false alarms.

**Decision.** `engine/trainer.py` is a small loop we wrote (no Lightning). Telemetry reads **parameter** gradient
norms after `scaler.unscale_`, measures the real update-to-weight ratio from the parameter change around
`optimizer.step` (healthy ≈ 1e-3), and uses forward hooks sampled every N steps for activation statistics.
The Advisor is a rule engine over those signals; every rule cites its evidence and the affected nodes.

**Consequences.** Slightly more code to maintain, full control of AMP/accumulation/clipping ordering, and advice
that is relative (ratios between layers) instead of absolute magic numbers. Resumed runs reproduce uninterrupted
runs because RNG state is checkpointed.
