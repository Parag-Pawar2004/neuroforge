"""``GraphModule``: executes a compiled graph in topological order."""

from __future__ import annotations

import torch
from torch import fx, nn

from neuroforge.compiler.passes.validate import topo_order
from neuroforge.ir.schema import Graph
from neuroforge.ops import REGISTRY
from neuroforge.ops.registry import Shape


class GraphModule(nn.Module):
    """A trainable ``nn.Module`` built from a compiled :class:`Graph`."""

    def __init__(self, graph: Graph, shapes: dict[str, Shape], seed: int = 0) -> None:
        super().__init__()
        self.graph_ir = graph
        self.shapes = shapes
        self.input_ids = list(graph.inputs)
        self.output_ids = list(graph.outputs)
        self.order = [n for n in topo_order(graph)]
        nodes = graph.node_map()
        self.sources: dict[str, list[str]] = {}
        self.layers = nn.ModuleDict()
        # weights are initialised under a fixed seed so identical graphs give identical models
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for nid in self.order:
                node = nodes[nid]
                if node.op == "Input":
                    continue
                spec = REGISTRY[node.op]
                inc = graph.incoming(nid)
                self.sources[nid] = [e.src.node for e in inc]
                self.layers[nid] = spec.build(
                    [shapes[s] for s in self.sources[nid]], spec.parse_params(node.params)
                )

    def forward(self, *inputs: torch.Tensor):  # type: ignore[no-untyped-def]
        if len(inputs) != len(self.input_ids):
            raise TypeError(f"expected {len(self.input_ids)} inputs, got {len(inputs)}")
        return self._run(dict(zip(self.input_ids, inputs, strict=True)))

    def _run(self, env: dict[str, torch.Tensor]):  # type: ignore[no-untyped-def]
        for nid in self.order:
            if nid in env:
                continue
            env[nid] = self.layers[nid](*[env[s] for s in self.sources[nid]])
        outs = tuple(env[o] for o in self.output_ids)
        return outs[0] if len(outs) == 1 else outs

    # ----------------------------------------------------------------- helpers
    def example_inputs(self, batch: int = 2, seed: int = 0) -> tuple[torch.Tensor, ...]:
        g = torch.Generator().manual_seed(seed)
        return tuple(
            torch.randn(batch, *[int(d) for d in self.shapes[i][1:]], generator=g) for i in self.input_ids
        )

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict with the ``layers.`` prefix stripped, matching generated source keys."""
        return {
            k.removeprefix("layers."): v.detach().cpu().contiguous() for k, v in self.state_dict().items()
        }

    def trace(self) -> fx.GraphModule:
        """Trace with torch.fx so the graph is inspectable and printable."""
        names = ", ".join(self.input_ids)
        mapping = ", ".join(f"{k!r}: {k}" for k in self.input_ids)
        ns: dict[str, object] = {}
        exec(f"def forward(self, {names}):\n    return self.inner._run({{{mapping}}})", ns)  # noqa: S102
        wrapper = type("Traced", (nn.Module,), {"forward": ns["forward"]})()
        wrapper.inner = self  # type: ignore[assignment]
        return fx.symbolic_trace(wrapper)

    def layer_of(self, param_name: str) -> str:
        """Map a parameter name to the owning node id."""
        parts = param_name.split(".")
        return parts[1] if parts[0] == "layers" and len(parts) > 1 else parts[0]
