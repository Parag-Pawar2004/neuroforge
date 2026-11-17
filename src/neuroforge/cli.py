"""``neuroforge`` command line: compile, export, explain, guided, serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from neuroforge.compiler import compile_graph
from neuroforge.ir.schema import Graph


def _load(path: str) -> Graph:
    return Graph.from_json(Path(path).read_text())


def cmd_compile(args: argparse.Namespace) -> int:
    graph = _load(args.graph)
    res = compile_graph(graph, n_rows=args.rows)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1
    for d in res.diagnostics:
        print(d.render(), file=sys.stderr if d.severity.value == "error" else sys.stdout)
    if not res.ok:
        print(f"\ncompile failed with {len(res.errors)} error(s)", file=sys.stderr)
        return 1
    print(
        f"compiled {len(res.graph.nodes)} nodes in {res.timings_ms['total']:.1f} ms | "
        f"{res.cost.params:,} params | {res.cost.flops:,} FLOPs/sample"
    )
    if args.emit == "py":
        from neuroforge.codegen.source_gen import generate_source

        code = generate_source(res.graph, res.shapes)
        if args.out:
            Path(args.out).write_text(code)
            print(f"wrote {args.out}")
        else:
            print(code)
    elif args.emit == "shapes":
        for nid, shp in res.shapes.items():
            print(f"{nid:20s} {shp}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from neuroforge.codegen.equivalence import check_equivalence
    from neuroforge.codegen.export import export_all

    res = compile_graph(_load(args.graph))
    if not res.ok:
        for d in res.errors:
            print(d.render(), file=sys.stderr)
        return 1
    module = res.build_module()
    out = export_all(module, args.out)
    for kind, path in out.files.items():
        print(f"  {kind:12s} {path}")
    for kind, err in out.errors.items():
        print(f"  {kind:12s} FAILED {err}", file=sys.stderr)
    report = check_equivalence(module)
    print("equivalence:", report.summary())
    return 0 if report.ok and not out.errors else 1


def cmd_explain(args: argparse.Namespace) -> int:
    from neuroforge.ops import REGISTRY

    spec = REGISTRY.get(args.op)
    if spec is None:
        print(f"unknown op {args.op!r}; choose from: {', '.join(sorted(REGISTRY))}", file=sys.stderr)
        return 1
    print(f"{spec.name}: {spec.description}\n\n{spec.explain}")
    return 0


def cmd_guided(args: argparse.Namespace) -> int:
    from neuroforge.guided import run_guided

    result = run_guided(args.csv, args.target, out_dir=args.out, epochs=args.epochs, seed=args.seed)
    print(result.summary())
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("neuroforge.server.app:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="neuroforge", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compile", help="validate, infer shapes and optionally emit code")
    c.add_argument("graph")
    c.add_argument("--emit", choices=["py", "shapes"], default=None)
    c.add_argument("--out", default=None)
    c.add_argument("--rows", type=int, default=None, help="training rows (enables overfit warnings)")
    c.add_argument("--json", action="store_true")
    c.set_defaults(fn=cmd_compile)

    e = sub.add_parser("export", help="export .py/.safetensors/.pt2/.onnx and prove equivalence")
    e.add_argument("graph")
    e.add_argument("--out", required=True)
    e.set_defaults(fn=cmd_export)

    x = sub.add_parser("explain", help="plain-English explanation of an op")
    x.add_argument("op")
    x.set_defaults(fn=cmd_explain)

    g = sub.add_parser("guided", help="CSV -> trained, explained, deployable model")
    g.add_argument("csv")
    g.add_argument("--target", required=True)
    g.add_argument("--out", default="nf_run")
    g.add_argument("--epochs", type=int, default=60)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(fn=cmd_guided)

    s = sub.add_parser("serve", help="run the Studio web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
