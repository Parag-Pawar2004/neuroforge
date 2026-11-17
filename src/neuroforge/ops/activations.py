"""Activation functions."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from neuroforge.ops.registry import CodeTemplate, OpSpec, Shape, ShapeError, register


class _NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _LeakyParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    negative_slope: float = Field(default=0.01, ge=0.0, lt=1.0)


def _same(name: str):  # type: ignore[no-untyped-def]
    def infer(ins: list[Shape], p: BaseModel) -> Shape:
        if len(ins) != 1:
            raise ShapeError("NF0102", f"{name} takes exactly 1 input, got {len(ins)}")
        return list(ins[0])

    return infer


def _act_flops(ins: list[Shape], out: Shape, p: BaseModel) -> int:
    n = 1
    for d in out[1:]:
        n *= int(d)
    return n


def _build_act(cls: type[nn.Module]):  # type: ignore[no-untyped-def]
    return lambda ins, p: cls()


def _code_act(cls: type[nn.Module]):  # type: ignore[no-untyped-def]
    return lambda ins, p: CodeTemplate(f"nn.{cls.__name__}()", "{mod}({a0})")


_EXPLAIN = {
    "ReLU": "Outputs max(0, x). Fast and the default choice, but neurons that only ever see "
    "negative values go 'dead'.",
    "GELU": "A smooth ReLU used in Transformers. A good default for tabular and sequence models.",
    "SiLU": "x * sigmoid(x), a smooth, self-gated activation that often beats ReLU in CNNs.",
    "Mish": "A smooth, non-monotonic activation: x * tanh(softplus(x)).",
    "LeakyReLU": "Like ReLU but lets a small slope through for negatives so neurons never die.",
    "Tanh": "Squashes values into (-1, 1). Can make gradients vanish in deep stacks.",
    "Sigmoid": "Squashes values into (0, 1). Use for probabilities, avoid in hidden layers.",
}

for _name, _cls in (
    ("ReLU", nn.ReLU),
    ("GELU", nn.GELU),
    ("SiLU", nn.SiLU),
    ("Mish", nn.Mish),
    ("Tanh", nn.Tanh),
    ("Sigmoid", nn.Sigmoid),
):
    register(
        OpSpec(
            name=_name,
            category="activation",
            description=_EXPLAIN[_name],
            params_model=_NoParams,
            min_inputs=1,
            max_inputs=1,
            infer=_same(_name),
            build=_build_act(_cls),
            codegen=_code_act(_cls),
            flops=_act_flops,
            explain=_EXPLAIN[_name],
            tags=("activation",),
        )
    )

register(
    OpSpec(
        name="LeakyReLU",
        category="activation",
        description=_EXPLAIN["LeakyReLU"],
        params_model=_LeakyParams,
        min_inputs=1,
        max_inputs=1,
        infer=_same("LeakyReLU"),
        build=lambda ins, p: nn.LeakyReLU(p.negative_slope),
        codegen=lambda ins, p: CodeTemplate(f"nn.LeakyReLU({p.negative_slope})", "{mod}({a0})"),
        explain=_EXPLAIN["LeakyReLU"],
        tags=("activation",),
    )
)
