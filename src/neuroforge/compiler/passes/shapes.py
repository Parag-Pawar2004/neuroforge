"""Shape inference on the meta device with a symbolic batch dimension.

Primary path: build each node's module on ``torch.device("meta")`` and push a meta
tensor through it in topological order, which costs no memory or compute. Each op's
hand-written ``infer`` rule runs first as a precondition check (it produces the
friendly NF02xx diagnostics) and is the fallback when an op is not meta-compatible.
"""

from __future__ import annotations

import torch

from neuroforge.compiler import fixes
from neuroforge.compiler.diagnostics import Diagnostic, EdgeLoc, error, warning
from neuroforge.compiler.passes.validate import topo_order
from neuroforge.ir.schema import Graph
from neuroforge.ops import REGISTRY, ShapeError
from neuroforge.ops.registry import Shape, fmt_shape

META_BATCH = 2


def _to_meta(shape: Shape) -> torch.Tensor:
    concrete = [META_BATCH if d == "B" else int(d) for d in shape]
    return torch.empty(concrete, device="meta")


def _from_meta(t: torch.Tensor) -> Shape:
    dims: Shape = ["B"]
    dims.extend(int(d) for d in t.shape[1:])
    return dims


def infer_shapes(
    graph: Graph, use_meta: bool = True
) -> tuple[dict[str, Shape], list[Diagnostic], dict[str, int]]:
    """Return ``(shapes, diagnostics, stats)``. Nodes downstream of an error are skipped."""
    shapes: dict[str, Shape] = {}
    tensors: dict[str, torch.Tensor] = {}
    diags: list[Diagnostic] = []
    stats = {"meta": 0, "fallback": 0}
    nodes = graph.node_map()

    for nid in topo_order(graph):
        node = nodes[nid]
        spec = REGISTRY[node.op]
        inc = graph.incoming(nid)
        if any(e.src.node not in shapes for e in inc):
            continue  # upstream failed; do not cascade
        in_shapes = [shapes[e.src.node] for e in inc]
        params = spec.parse_params(node.params)
        try:
            hand = spec.infer(in_shapes, params)
        except ShapeError as exc:
            diags.append(_shape_diag(graph, nid, node.op, in_shapes, exc))
            continue

        out = hand
        if use_meta and spec.meta_ok:
            try:
                with torch.device("meta"):
                    module = spec.build(in_shapes, params)
                    result = module(*[tensors[e.src.node] for e in inc]) if inc else None
                if result is not None:
                    out = _from_meta(result)
                    tensors[nid] = result
                    stats["meta"] += 1
                else:
                    tensors[nid] = _to_meta(hand)
            except Exception:  # op not meta-compatible: use the registry rule
                stats["fallback"] += 1
                tensors[nid] = _to_meta(hand)
            if out != hand:
                diags.append(
                    warning(
                        "NF0290",
                        f"internal: meta inference ({fmt_shape(out)}) disagrees with the "
                        f"{node.op} shape rule ({fmt_shape(hand)}) at {nid!r}",
                        nodes=[nid],
                    )
                )
        else:
            tensors[nid] = _to_meta(hand)
        shapes[nid] = out
    return shapes, diags, stats


def _shape_diag(graph: Graph, nid: str, op: str, in_shapes: list[Shape], exc: ShapeError) -> Diagnostic:
    inc = graph.incoming(nid)
    notes = [
        f'input {i} from "{e.src.node}": {fmt_shape(s)}'
        for i, (e, s) in enumerate(zip(inc, in_shapes, strict=True))
    ]
    code, fix = exc.code, None
    if code == "NF0203":
        fix = fixes.suggest_merge_projection(graph, nid, in_shapes)
    elif code == "NF0201" and op == "Dense" and in_shapes and len(in_shapes[0]) > 3:
        code = "NF0210"
        fix = fixes.suggest_flatten(graph, nid)
        exc.message = (
            f"Dense at {nid!r} received a rank-{len(in_shapes[0])} tensor "
            f"{fmt_shape(in_shapes[0])}; it needs a flat vector"
        )
        exc.help = "flatten the feature map before the Dense layer"
    return error(
        code,
        exc.message if code == "NF0210" or f'"{nid}"' in exc.message else f'{exc.message} (node "{nid}")',
        nodes=[nid],
        edges=[EdgeLoc(src=e.src.node, dst=nid, dst_port=e.dst.port) for e in inc],
        notes=notes,
        help=exc.help or (fix.description if fix else None),
        fix=fix,
    )


def shape_pass(graph: Graph) -> tuple[Graph, list[Diagnostic]]:
    _, diags, _ = infer_shapes(graph)
    return graph, diags
