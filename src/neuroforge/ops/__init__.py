"""Op registry and built-in ops. Importing this package registers every op."""

from neuroforge.ops import activations, advanced, layers, merge  # noqa: F401
from neuroforge.ops.registry import REGISTRY, OpSpec, ShapeError, get_op, list_ops

__all__ = ["REGISTRY", "OpSpec", "ShapeError", "get_op", "list_ops"]
