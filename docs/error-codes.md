# NeuroForge diagnostic codes

Diagnostics look like compiler output: a code, a severity, the exact nodes/edges involved, a message,
and (where one exists) a machine-applicable **fix** that is shown as a graph diff and applied only when
you approve it. Nothing is ever repaired silently.

```
error[NF0203]: shape mismatch at Add: input 0 is [B, 128, 16, 16] but input 1 is [B, 64, 32, 32] (node "skip_merge")
  ├─ input 0 from "conv3": [B, 128, 16, 16]
  ├─ input 1 from "block_input": [B, 64, 32, 32]
  = help: make the shapes equal, e.g. with a projection layer on the skip path
  = fix available: insert a projection (1x1 Conv2D(128, stride=2)) on the mismatched path
```

## NF01xx: structure (errors unless noted)

| code | meaning |
|---|---|
| NF0101 | The graph contains a cycle; the cycle path is reported (`a -> b -> a`). |
| NF0102 | Wrong number of inputs for an op, or non-contiguous input ports. |
| NF0103 | *(warning)* A node does not contribute to any output. |
| NF0104 | Unknown op name. |
| NF0105 | Invalid op parameters (details listed per field). |
| NF0106 | Duplicate node id. |
| NF0107 | An edge references a node that does not exist. |
| NF0108 | Bad `inputs`/`outputs` declaration (missing, not an `Input` op, `Input` not declared). |
| NF0109 | Two edges feed the same input port. |
| NF0110 | An edge uses a source port other than 0 (all ops have one output). |

## NF02xx: shapes (errors)

| code | meaning | fix offered |
|---|---|---|
| NF0201 | Op received the wrong rank or a non-concrete dimension. | none |
| NF0202 | Kernel/pooling window does not fit the spatial size. | none |
| NF0203 | Add/Multiply inputs have different shapes. | insert a 1×1 Conv2D (stride inferred) or Dense projection on the mismatched path |
| NF0204 | Concat inputs differ outside the concat axis, or the axis is out of range. | none |
| NF0205 | The embedding size (SelfAttention, TransformerBlock) or `out_features` (GATConv) is not divisible by `heads`. | none |
| NF0206 | A graph layer's adjacency input is not `[B, N, N]` for the `N` nodes on port 0 (often: the two inputs are swapped). | none |
| NF0210 | Dense received a rank > 3 tensor (e.g. straight after a convolution). | insert an explicit `Flatten` |
| NF0290 | *(warning, internal)* meta-device inference disagrees with the op's hand-written shape rule. This is a bug in an op definition; please report it. | none |

## NF03xx: cost and optimization notes

| code | severity | meaning |
|---|---|---|
| NF0301 | warning | More than 10× as many parameters as training rows: likely to overfit. |
| NF0302 | warning | Activations need more than 64 MiB per sample. |
| NF0304 | info | A no-op node (`Identity`, `Dropout(p=0)`, `Flatten` after `Flatten`) was removed by the canonicalizer. |
| NF0305 | info | Conv → BatchNorm → activation chains found; ONNX Runtime fuses these at load time. |

## NF04xx: training-time advice (from the Advisor)

| code | signal | suggestion |
|---|---|---|
| NF0401 | Early layers' update-to-weight ratio is >100× smaller than the last layers' | residual connections / normalization; prefer GELU/SiLU |
| NF0402 | >50 % of units in an activation layer are dead | lower LR, LeakyReLU/GELU |
| NF0403 | Loss became NaN/Inf | gradient clipping, lower LR, bf16 |
| NF0404 | Validation loss rose ≥5 % above its best while training loss kept falling | more Dropout/weight decay, smaller model |
| NF0405 | Training loss flat from the start | LR finder; check target alignment |
| NF0406 | Median update-to-weight ratio > 0.05 | lower the learning rate |
| NF0407 | Median update-to-weight ratio < 1e-5 | raise the learning rate |
