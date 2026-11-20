"""Op registry: every op is registered exactly once, here is the contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel
from torch import nn

Shape = list[int | str]  # first entry is the symbolic batch dim "B"


class ShapeError(Exception):
    """Raised by an op's ``infer``/``check`` rule; carries an NF error code."""

    def __init__(self, code: str, message: str, help: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.help = help


@dataclass(frozen=True)
class CodeTemplate:
    """How an op appears in generated source.

    ``init`` is a constructor expression (or ``None`` for functional ops).
    ``call`` is a format string; available keys: ``mod`` (``self.<id>``),
    ``args`` (comma separated), ``plus`` (``a + b``), ``times`` (``a * b``),
    ``list`` (``[a, b]``) and ``a0, a1, ...`` for individual arguments.
    """

    init: str | None
    call: str


@dataclass
class OpSpec:
    name: str
    category: str
    description: str
    params_model: type[BaseModel]
    min_inputs: int
    max_inputs: int | None  # None = unbounded
    infer: Callable[[list[Shape], Any], Shape]
    build: Callable[[list[Shape], Any], nn.Module]
    codegen: Callable[[list[Shape], Any], CodeTemplate]
    flops: Callable[[list[Shape], Shape, Any], int] = lambda ins, out, p: 0
    explain: str = ""
    onnx_ok: bool = True
    meta_ok: bool = True
    prelude: str | None = None  # name of a block in ops/preludes.py the generated code must define
    tags: tuple[str, ...] = field(default_factory=tuple)

    def parse_params(self, params: dict[str, Any]) -> Any:
        return self.params_model.model_validate(params)

    def json_schema(self) -> dict[str, Any]:
        return self.params_model.model_json_schema()


REGISTRY: dict[str, OpSpec] = {}


def register(spec: OpSpec) -> OpSpec:
    if spec.name in REGISTRY:
        raise ValueError(f"op {spec.name!r} registered twice")
    REGISTRY[spec.name] = spec
    return spec


def get_op(name: str) -> OpSpec:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown op {name!r}") from None


def list_ops() -> list[OpSpec]:
    return sorted(REGISTRY.values(), key=lambda s: (s.category, s.name))


def prod(dims: list[int | str]) -> int:
    out = 1
    for d in dims:
        if not isinstance(d, int):
            raise ShapeError("NF0201", f"cannot take product over symbolic dim {d!r}")
        out *= d
    return out


def require_rank(op: str, shape: Shape, ranks: tuple[int, ...]) -> None:
    if len(shape) not in ranks:
        want = " or ".join(str(r) for r in ranks)
        raise ShapeError(
            "NF0201",
            f"{op} expects a rank-{want} input but got rank {len(shape)}: {fmt_shape(shape)}",
        )


def fmt_shape(shape: Shape) -> str:
    return "[" + ", ".join(str(d) for d in shape) + "]"
