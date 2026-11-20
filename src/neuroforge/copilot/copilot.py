"""Text -> graph. The LLM proposes either a full graph or a patch; the compiler validates and
shape-checks every proposal, and invalid ones go back to the LLM with the diagnostics (max 3 retries).
The model is never trusted: nothing reaches the user that did not compile."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from neuroforge.compiler import apply_fix, compile_graph
from neuroforge.compiler.diagnostics import Fix, PatchOp
from neuroforge.ir.schema import Graph
from neuroforge.ops import REGISTRY
from neuroforge.recommender import cnn_graph, mlp_graph
from neuroforge.templates import gnn_graph, ode_graph, pinn_graph, recurrent_graph, transformer_graph


class LLM(Protocol):
    def complete(self, system: str, messages: list[dict[str, str]]) -> str: ...


@dataclass
class CopilotResult:
    graph: Graph | None
    ok: bool
    attempts: int
    log: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)


def op_catalog() -> str:
    rows = []
    for spec in REGISTRY.values():
        props = spec.json_schema().get("properties", {})
        params = {k: v.get("type", "any") for k, v in props.items()}
        rows.append(
            f"- {spec.name}({json.dumps(params)}) inputs={spec.min_inputs}..{spec.max_inputs or 'n'}: {spec.description}"
        )
    return "\n".join(rows)


SYSTEM = (
    """You design neural networks as JSON graphs for the NeuroForge compiler.
Reply with ONE JSON object and nothing else, in one of two forms:
  {"graph": {"name": str, "inputs": [ids], "outputs": [ids], "nodes": [{"id","op","params"}],
             "edges": [{"src": {"node": id, "port": 0}, "dst": {"node": id, "port": <argument index>}}]}}
  {"patch": [ {"kind": "add_node", "node": {...}} | {"kind": "add_edge", "edge": {...}} |
              {"kind": "remove_edge", "edge": {...}} | {"kind": "remove_node", "node_id": id} |
              {"kind": "set_param", "node_id": id, "key": str, "value": any} |
              {"kind": "set_outputs", "outputs": [ids]} ]}
Node ids must be valid lowercase Python identifiers. Every Input node must be listed in "inputs".
The batch dimension is implicit. Merge ops (Add, Concat, Multiply) take several edges whose dst.port are 0,1,2...
Available ops:
"""
    + "{catalog}"
)


def _extract_json(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object found in the reply")
    return json.loads(m.group(0))  # type: ignore[no-any-return]


def _apply_patch(graph: Graph, patch: list[dict[str, Any]]) -> Graph:
    ops = [PatchOp.model_validate(p) for p in patch]
    return apply_fix(graph, Fix(description="copilot patch", ops=ops))


def propose_graph(
    prompt: str,
    llm: LLM,
    current: Graph | None = None,
    n_rows: int | None = None,
    max_retries: int = 3,
) -> CopilotResult:
    system = SYSTEM.replace("{catalog}", op_catalog())
    user = f"Request: {prompt}\n"
    if current is not None:
        user += "Current graph (modify it with a patch or replace it):\n" + current.to_json(None)
    messages = [{"role": "user", "content": user}]
    result = CopilotResult(None, False, 0)
    for attempt in range(1, max_retries + 2):  # first try + retries
        result.attempts = attempt
        reply = llm.complete(system, messages)
        result.log.append(f"attempt {attempt}: received {len(reply)} chars")
        try:
            payload = _extract_json(reply)
            if "patch" in payload:
                if current is None:
                    raise ValueError("a patch needs a current graph")
                graph = _apply_patch(current, payload["patch"])
            else:
                graph = Graph.from_dict(payload.get("graph", payload))
        except Exception as exc:
            feedback = f"Your reply could not be parsed: {type(exc).__name__}: {exc}"
            result.log.append(feedback)
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": feedback + "\nFix it and reply with JSON only."},
            ]
            continue
        comp = compile_graph(graph, n_rows=n_rows)
        if comp.ok:
            result.graph, result.ok = comp.graph, True
            result.diagnostics = [d.render() for d in comp.diagnostics]
            return result
        rendered = "\n".join(d.render() for d in comp.errors)
        result.log.append("compiler rejected the proposal:\n" + rendered)
        result.diagnostics = [d.render() for d in comp.errors]
        messages += [
            {"role": "assistant", "content": reply},
            {
                "role": "user",
                "content": "The compiler rejected your graph:\n"
                + rendered
                + "\nFix it and reply with JSON only.",
            },
        ]
    return result


class AnthropicLLM:
    """Claude via the Anthropic API (needs ``pip install neuroforge[llm]`` and ANTHROPIC_API_KEY)."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        self.model = model or os.environ.get("NEUROFORGE_LLM_MODEL", "claude-sonnet-5-5")

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        msg = self.client.messages.create(model=self.model, max_tokens=4000, system=system, messages=messages)  # type: ignore[arg-type]
        return "".join(str(getattr(b, "text", "")) for b in msg.content if getattr(b, "type", "") == "text")


class RuleBasedLLM:
    """Offline fallback: keyword rules that emit the same JSON an LLM would. Good enough for demos and tests."""

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        text = messages[0]["content"].lower()
        m = re.search(r"request: (.*)", text)
        req = m.group(1) if m else text
        classes = int(next(iter(re.findall(r"(\d+)\s*(?:classes|categories|labels)", req)), 2))
        feats = int(next(iter(re.findall(r"(\d+)\s*(?:features|columns|inputs)", req)), 10))
        small = any(w in req for w in ("small", "tiny", "simple", "light"))
        out = 1 if classes == 2 and "regress" not in req else classes
        steps = int(next(iter(re.findall(r"(\d+)\s*(?:steps|timesteps|time steps)", req)), 16))
        nodes = int(next(iter(re.findall(r"(\d+)\s*nodes", req)), 20))
        if any(w in req for w in ("image", "cnn", "picture", "photo", "convolution")):
            g = cnn_graph(3, 32, classes, width=8 if small else 16, name="copilot_cnn")
        elif any(w in req for w in ("pinn", "physics", "pde", "differential equation")):
            g = pinn_graph(in_dim=3 if "3d" in req or "2d" in req else 2, width=32 if small else 64)
        elif re.search(r"\bgraph\b|\bgnn\b|molecule|social network|citation", req):
            layer = (
                "GATConv"
                if re.search(r"\bgat\b|attention", req)
                else "GINConv"
                if re.search(r"\bgin\b|isomorphism", req)
                else "SAGEConv"
                if "sage" in req
                else "GCNConv"
            )
            level = any(w in req for w in ("graph classification", "molecule", "whole graph", "per graph"))
            g = gnn_graph(nodes, feats, classes, layer=layer, hidden=16 if small else 32, graph_level=level)
        elif re.search(r"\bode\b|neural ode|continuous", req):
            g = ode_graph(feats, out, hidden=16 if small else 32)
        elif re.search(r"\blstm\b|\bgru\b|recurrent|\brnn\b|time series|forecast", req):
            kind = "GRU" if "gru" in req else "LSTM"
            g = recurrent_graph(steps, feats, out, kind=kind, hidden=16 if small else 32)
        elif any(w in req for w in ("attention", "transformer", "sequence")):
            g = transformer_graph(steps, feats, classes, depth=1 if small else 2)
        else:
            hidden = [16] if small else [64, 32]
            if any(w in req for w in ("deep", "residual", "skip")):
                hidden = [32, 32, 32, 32]
            g = mlp_graph(
                feats,
                1 if classes == 2 and "regress" not in req else classes,
                hidden,
                dropout=0.2,
                residual="residual" in req or "skip" in req,
                name="copilot_mlp",
            )
        return json.dumps({"graph": g.model_dump(mode="json")})


def default_llm() -> LLM:
    """Claude if configured, otherwise the offline rule-based copilot."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return AnthropicLLM()
        except Exception:
            pass
    return RuleBasedLLM()
