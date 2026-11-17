"""The NeuroForge compiler: validate -> infer -> canonicalize -> fuse -> cost -> lower."""

from neuroforge.compiler.diagnostics import Diagnostic, Fix, PatchOp, Severity
from neuroforge.compiler.fixes import apply_fix
from neuroforge.compiler.pipeline import CompileError, CompileResult, compile_graph

__all__ = [
    "CompileError",
    "CompileResult",
    "Diagnostic",
    "Fix",
    "PatchOp",
    "Severity",
    "apply_fix",
    "compile_graph",
]
