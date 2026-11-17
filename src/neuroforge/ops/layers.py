"""Core layers: Input, Dense, convolutions, normalization, pooling, attention."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from neuroforge.ops.registry import (
    CodeTemplate,
    OpSpec,
    Shape,
    ShapeError,
    fmt_shape,
    prod,
    register,
    require_rank,
)


class _P(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _single(op: str, shapes: list[Shape]) -> Shape:
    if len(shapes) != 1:
        raise ShapeError("NF0102", f"{op} takes exactly 1 input, got {len(shapes)}")
    return shapes[0]


# ------------------------------------------------------------------- Input
class InputParams(_P):
    shape: list[int] = Field(description="Per-sample shape, without the batch dimension")


def _input_infer(ins: list[Shape], p: InputParams) -> Shape:
    if not p.shape or any(d <= 0 for d in p.shape):
        raise ShapeError("NF0105", f"Input shape must be positive integers, got {p.shape}")
    return ["B", *p.shape]


register(
    OpSpec(
        name="Input",
        category="io",
        description="Where data enters the model. Its shape excludes the batch size.",
        params_model=InputParams,
        min_inputs=0,
        max_inputs=0,
        infer=_input_infer,
        build=lambda ins, p: nn.Identity(),
        codegen=lambda ins, p: CodeTemplate(None, "{a0}"),
        explain="The entry point of your model. If each row of your table has 12 numbers, "
        "the input shape is [12].",
    )
)


# ------------------------------------------------------------------- Dense
class DenseParams(_P):
    out_features: int = Field(gt=0)
    bias: bool = True


def _dense_infer(ins: list[Shape], p: DenseParams) -> Shape:
    s = _single("Dense", ins)
    require_rank("Dense", s, (2, 3))
    if not isinstance(s[-1], int):
        raise ShapeError("NF0201", "Dense needs a concrete last dimension")
    return [*s[:-1], p.out_features]


def _dense_flops(ins: list[Shape], out: Shape, p: DenseParams) -> int:
    inner = prod(out[1:-1]) if len(out) > 2 else 1
    return 2 * int(ins[0][-1]) * p.out_features * inner  # type: ignore[call-overload]


register(
    OpSpec(
        name="Dense",
        category="layer",
        description="Fully-connected layer: every output is a weighted sum of all inputs.",
        params_model=DenseParams,
        min_inputs=1,
        max_inputs=1,
        infer=_dense_infer,
        build=lambda ins, p: nn.Linear(int(ins[0][-1]), p.out_features, bias=p.bias),
        codegen=lambda ins, p: CodeTemplate(
            f"nn.Linear({ins[0][-1]}, {p.out_features}, bias={p.bias})", "{mod}({a0})"
        ),
        flops=_dense_flops,
        explain="A Dense layer mixes all of its inputs together. Stacking Dense layers with "
        "activations in between lets the model learn non-linear patterns.",
    )
)


# ------------------------------------------------------------------- Conv
class ConvParams(_P):
    out_channels: int = Field(gt=0)
    kernel_size: int = Field(default=3, gt=0)
    stride: int = Field(default=1, gt=0)
    padding: int = Field(default=0, ge=0)
    bias: bool = True


def _conv_out(size: int | str, p: ConvParams, op: str) -> int:
    if not isinstance(size, int):
        raise ShapeError("NF0201", f"{op} needs concrete spatial dims")
    out = (size + 2 * p.padding - p.kernel_size) // p.stride + 1
    if size + 2 * p.padding < p.kernel_size or out <= 0:
        raise ShapeError(
            "NF0202",
            f"{op} kernel {p.kernel_size} (padding {p.padding}) does not fit a spatial size of {size}",
            help="reduce kernel_size, add padding, or remove an earlier pooling/stride",
        )
    return out


def _conv_infer(rank: int, op: str) -> Any:
    def infer(ins: list[Shape], p: ConvParams) -> Shape:
        s = _single(op, ins)
        require_rank(op, s, (rank,))
        return [s[0], p.out_channels, *[_conv_out(d, p, op) for d in s[2:]]]

    return infer


def _conv_flops(ins: list[Shape], out: Shape, p: ConvParams) -> int:
    k = p.kernel_size ** (len(out) - 2)
    return 2 * int(ins[0][1]) * k * prod(out[1:])  # type: ignore[call-overload]


def _conv_build(cls: type[nn.Module]) -> Any:
    def build(ins: list[Shape], p: ConvParams) -> nn.Module:
        return cls(  # type: ignore[call-arg]
            int(ins[0][1]), p.out_channels, p.kernel_size, p.stride, p.padding, bias=p.bias
        )

    return build


def _conv_code(name: str) -> Any:
    def code(ins: list[Shape], p: ConvParams) -> CodeTemplate:
        return CodeTemplate(
            f"nn.{name}({ins[0][1]}, {p.out_channels}, kernel_size={p.kernel_size}, "
            f"stride={p.stride}, padding={p.padding}, bias={p.bias})",
            "{mod}({a0})",
        )

    return code


for _op, _rank, _cls in (("Conv1D", 3, nn.Conv1d), ("Conv2D", 4, nn.Conv2d)):
    register(
        OpSpec(
            name=_op,
            category="layer",
            description=f"{_op}: slides small learnable filters over the input to detect local patterns.",
            params_model=ConvParams,
            min_inputs=1,
            max_inputs=1,
            infer=_conv_infer(_rank, _op),
            build=_conv_build(_cls),
            codegen=_conv_code(_cls.__name__),
            flops=_conv_flops,
            explain="A convolution looks at a small window (the kernel) and slides it across "
            "the input, reusing the same weights everywhere. That is why CNNs need far fewer "
            "parameters than Dense layers on images.",
        )
    )


# ------------------------------------------------------------------- Pooling
class PoolParams(_P):
    kernel_size: int = Field(default=2, gt=0)
    stride: int | None = Field(default=None, gt=0)


def _pool_infer(ins: list[Shape], p: PoolParams) -> Shape:
    s = _single("MaxPool2D", ins)
    require_rank("MaxPool2D", s, (4,))
    st = p.stride or p.kernel_size
    out: list[int | str] = [s[0], s[1]]
    for d in s[2:]:
        if not isinstance(d, int) or d < p.kernel_size:
            raise ShapeError("NF0202", f"MaxPool2D kernel {p.kernel_size} does not fit spatial size {d}")
        out.append((d - p.kernel_size) // st + 1)
    return out


register(
    OpSpec(
        name="MaxPool2D",
        category="layer",
        description="Keeps the strongest response in each window, shrinking the image.",
        params_model=PoolParams,
        min_inputs=1,
        max_inputs=1,
        infer=_pool_infer,
        build=lambda ins, p: nn.MaxPool2d(p.kernel_size, p.stride or p.kernel_size),
        codegen=lambda ins, p: CodeTemplate(
            f"nn.MaxPool2d({p.kernel_size}, {p.stride or p.kernel_size})", "{mod}({a0})"
        ),
        explain="Pooling throws away exact positions and keeps the strongest signal in each "
        "window, so the model cares about *what* is there, not exactly *where*.",
    )
)


class EmptyParams(_P):
    pass


def _gap_infer(ins: list[Shape], p: EmptyParams) -> Shape:
    s = _single("GlobalAvgPool2D", ins)
    require_rank("GlobalAvgPool2D", s, (4,))
    return [s[0], s[1]]


register(
    OpSpec(
        name="GlobalAvgPool2D",
        category="layer",
        description="Averages each channel over the whole image, producing one number per channel.",
        params_model=EmptyParams,
        min_inputs=1,
        max_inputs=1,
        infer=_gap_infer,
        build=lambda ins, p: nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()),
        codegen=lambda ins, p: CodeTemplate(
            "nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())", "{mod}({a0})"
        ),
        explain="Collapses an image feature map to a short vector, a clean bridge from "
        "convolutions to a final Dense layer.",
    )
)


# ------------------------------------------------------------------- Norms
def _bn_infer(ins: list[Shape], p: EmptyParams) -> Shape:
    s = _single("BatchNorm", ins)
    require_rank("BatchNorm", s, (2, 3, 4))
    return list(s)


def _bn_build(ins: list[Shape], p: EmptyParams) -> nn.Module:
    c = int(ins[0][1])
    return nn.BatchNorm2d(c) if len(ins[0]) == 4 else nn.BatchNorm1d(c)


def _bn_code(ins: list[Shape], p: EmptyParams) -> CodeTemplate:
    cls = "BatchNorm2d" if len(ins[0]) == 4 else "BatchNorm1d"
    return CodeTemplate(f"nn.{cls}({ins[0][1]})", "{mod}({a0})")


register(
    OpSpec(
        name="BatchNorm",
        category="norm",
        description="Normalizes each channel across the batch to stabilize and speed up training.",
        params_model=EmptyParams,
        min_inputs=1,
        max_inputs=1,
        infer=_bn_infer,
        build=_bn_build,
        codegen=_bn_code,
        flops=lambda ins, out, p: 4 * prod(out[1:]),
        explain="Rescales activations to a steady range so later layers aren't chasing a "
        "moving target. Needs batch size > 1 during training.",
    )
)


def _ln_infer(ins: list[Shape], p: EmptyParams) -> Shape:
    s = _single("LayerNorm", ins)
    require_rank("LayerNorm", s, (2, 3))
    return list(s)


register(
    OpSpec(
        name="LayerNorm",
        category="norm",
        description="Normalizes the features of each sample independently (works for any batch size).",
        params_model=EmptyParams,
        min_inputs=1,
        max_inputs=1,
        infer=_ln_infer,
        build=lambda ins, p: nn.LayerNorm(int(ins[0][-1])),
        codegen=lambda ins, p: CodeTemplate(f"nn.LayerNorm({ins[0][-1]})", "{mod}({a0})"),
        flops=lambda ins, out, p: 5 * prod(out[1:]),
        explain="Like BatchNorm but computed per sample, so it behaves the same in training "
        "and inference and is the default in Transformers.",
    )
)


# ------------------------------------------------------------------- Dropout
class DropoutParams(_P):
    p: float = Field(default=0.2, ge=0.0, lt=1.0)


register(
    OpSpec(
        name="Dropout",
        category="regularization",
        description="Randomly switches off a fraction of neurons during training to fight overfitting.",
        params_model=DropoutParams,
        min_inputs=1,
        max_inputs=1,
        infer=lambda ins, p: list(_single("Dropout", ins)),
        build=lambda ins, p: nn.Dropout(p.p),
        codegen=lambda ins, p: CodeTemplate(f"nn.Dropout({p.p})", "{mod}({a0})"),
        explain="During training, Dropout randomly switches off 20% of neurons (if p=0.2) so "
        "the model can't memorize the training set. It does nothing at prediction time.",
    )
)


# ------------------------------------------------------------------- Flatten / Identity
def _flatten_infer(ins: list[Shape], p: EmptyParams) -> Shape:
    s = _single("Flatten", ins)
    if len(s) < 2:
        raise ShapeError("NF0201", "Flatten needs rank >= 2")
    return [s[0], prod(s[1:])]


register(
    OpSpec(
        name="Flatten",
        category="shape",
        description="Unrolls everything except the batch dimension into one long vector.",
        params_model=EmptyParams,
        min_inputs=1,
        max_inputs=1,
        infer=_flatten_infer,
        build=lambda ins, p: nn.Flatten(),
        codegen=lambda ins, p: CodeTemplate("nn.Flatten()", "{mod}({a0})"),
        explain="Turns a [channels, height, width] feature map into one long list of numbers "
        "so a Dense layer can read it.",
    )
)

register(
    OpSpec(
        name="Identity",
        category="shape",
        description="Passes the input through unchanged (removed by the canonicalizer).",
        params_model=EmptyParams,
        min_inputs=1,
        max_inputs=1,
        infer=lambda ins, p: list(_single("Identity", ins)),
        build=lambda ins, p: nn.Identity(),
        codegen=lambda ins, p: CodeTemplate("nn.Identity()", "{mod}({a0})"),
        explain="Does nothing. Useful as a placeholder while you rewire a graph.",
    )
)


# ------------------------------------------------------------------- Attention
class AttnParams(_P):
    heads: int = Field(default=4, gt=0)


def _attn_infer(ins: list[Shape], p: AttnParams) -> Shape:
    s = _single("SelfAttention", ins)
    require_rank("SelfAttention", s, (3,))
    if not isinstance(s[-1], int) or s[-1] % p.heads != 0:
        raise ShapeError(
            "NF0205",
            f"SelfAttention embedding dim {s[-1]} is not divisible by heads={p.heads}",
            help=f"choose heads that divide {s[-1]}",
        )
    return list(s)


class SelfAttention(nn.Module):
    """Multi-head self-attention over a [B, T, D] sequence."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x):  # type: ignore[no-untyped-def]
        return self.attn(x, x, x, need_weights=False)[0]


register(
    OpSpec(
        name="SelfAttention",
        category="layer",
        description="Multi-head self-attention: every position looks at every other position.",
        params_model=AttnParams,
        min_inputs=1,
        max_inputs=1,
        infer=_attn_infer,
        build=lambda ins, p: SelfAttention(int(ins[0][-1]), p.heads),
        codegen=lambda ins, p: CodeTemplate(f"SelfAttention({ins[0][-1]}, {p.heads})", "{mod}({a0})"),
        flops=lambda ins, out, p: (
            8 * prod(out[1:-1]) * int(out[-1]) ** 2  # type: ignore[call-overload]
            + 4 * prod(out[1:-1]) ** 2 * int(out[-1])
        ),  # type: ignore[call-overload]
        explain="Attention lets each element of a sequence decide which other elements matter "
        "to it. Input must be [batch, sequence, features].",
        onnx_ok=True,
        tags=("needs_prelude",),
    )
)

__all__ = ["SelfAttention", "fmt_shape", "Literal"]
