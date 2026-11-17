"""Multi-input merge ops: Add, Multiply, Concat."""

from __future__ import annotations

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from neuroforge.ops.registry import CodeTemplate, OpSpec, Shape, ShapeError, fmt_shape, register


class _NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConcatParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    axis: int = Field(default=1, ge=1)


class AddN(nn.Module):
    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        out = xs[0]
        for x in xs[1:]:
            out = out + x
        return out


class MulN(nn.Module):
    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        out = xs[0]
        for x in xs[1:]:
            out = out * x
        return out


class CatN(nn.Module):
    def __init__(self, axis: int) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        return torch.cat(list(xs), dim=self.axis)


def _elementwise(name: str):  # type: ignore[no-untyped-def]
    def infer(ins: list[Shape], p: BaseModel) -> Shape:
        if len(ins) < 2:
            raise ShapeError("NF0102", f"{name} needs at least 2 inputs, got {len(ins)}")
        first = ins[0]
        for i, s in enumerate(ins[1:], start=1):
            if s != first:
                raise ShapeError(
                    "NF0203",
                    f"shape mismatch at {name}: input 0 is {fmt_shape(first)} but "
                    f"input {i} is {fmt_shape(s)}",
                    help="make the shapes equal, e.g. with a projection layer on the skip path",
                )
        return list(first)

    return infer


def _concat_infer(ins: list[Shape], p: ConcatParams) -> Shape:
    if len(ins) < 2:
        raise ShapeError("NF0102", f"Concat needs at least 2 inputs, got {len(ins)}")
    first = ins[0]
    if p.axis >= len(first):
        raise ShapeError("NF0204", f"Concat axis {p.axis} out of range for {fmt_shape(first)}")
    total = 0
    for i, s in enumerate(ins):
        if len(s) != len(first) or any(
            a != b for k, (a, b) in enumerate(zip(s, first, strict=True)) if k != p.axis
        ):
            raise ShapeError(
                "NF0204",
                f"Concat inputs differ outside axis {p.axis}: input 0 is {fmt_shape(first)}, "
                f"input {i} is {fmt_shape(s)}",
            )
        total += int(s[p.axis])
    out = list(first)
    out[p.axis] = total
    return out


def _numel(out: Shape) -> int:
    n = 1
    for d in out[1:]:
        n *= int(d)
    return n


register(
    OpSpec(
        name="Add",
        category="merge",
        description="Element-wise sum of its inputs (residual / skip connections).",
        params_model=_NoParams,
        min_inputs=2,
        max_inputs=None,
        infer=_elementwise("Add"),
        build=lambda ins, p: AddN(),
        codegen=lambda ins, p: CodeTemplate(None, "{plus}"),
        flops=lambda ins, out, p: _numel(out) * (len(ins) - 1),
        explain="Adds two paths together. A residual connection adds the block's input to its "
        "output so gradients have a shortcut and very deep models can still train.",
    )
)
register(
    OpSpec(
        name="Multiply",
        category="merge",
        description="Element-wise product of its inputs (gating).",
        params_model=_NoParams,
        min_inputs=2,
        max_inputs=None,
        infer=_elementwise("Multiply"),
        build=lambda ins, p: MulN(),
        codegen=lambda ins, p: CodeTemplate(None, "{times}"),
        flops=lambda ins, out, p: _numel(out) * (len(ins) - 1),
        explain="Multiplies two paths. One path can act as a gate that scales the other.",
    )
)
register(
    OpSpec(
        name="Concat",
        category="merge",
        description="Joins its inputs along an axis.",
        params_model=ConcatParams,
        min_inputs=2,
        max_inputs=None,
        infer=_concat_infer,
        build=lambda ins, p: CatN(p.axis),
        codegen=lambda ins, p: CodeTemplate(None, f"torch.cat({{list}}, dim={p.axis})"),
        explain="Stacks several feature vectors or channel maps side by side so later layers "
        "see all of them.",
    )
)
