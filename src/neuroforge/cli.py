"""``neuroforge`` command line: compile, export, explain, ops, guided, research, pinn, ode, gnn, serve."""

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


def cmd_ops(args: argparse.Namespace) -> int:
    from neuroforge.ops import list_ops

    cat = None
    for spec in list_ops():
        if spec.category != cat:
            cat = spec.category
            print(f"\n{cat}")
        print(f"  {spec.name:20s} {spec.description}")
    return 0


def _progress(every: int):  # type: ignore[no-untyped-def]
    def cb(step: int, rec: object) -> None:
        if step % every == 0:
            print(f"  step {step:5d}  {rec}", flush=True)

    return cb


def cmd_pinn(args: argparse.Namespace) -> int:
    from neuroforge.sciml.artifacts import save_pinn
    from neuroforge.sciml.pinn import PROBLEMS, train_pinn

    if args.list:
        for name, make in PROBLEMS.items():
            prob = make()
            print(f"{name:20s} {prob.description}\n{'':20s} {prob.equation}")
        return 0
    print(
        f"training a PINN for {args.problem} ({args.steps} Adam steps"
        + (f" + {args.lbfgs} L-BFGS" if args.lbfgs else "")
        + ")"
    )
    res = train_pinn(
        args.problem,
        steps=args.steps,
        lr=args.lr,
        width=args.width,
        depth=args.depth,
        fourier=args.fourier,
        activation=args.activation,
        resample=args.resample,
        adaptive_weights=not args.no_adaptive,
        lbfgs_steps=args.lbfgs,
        seed=args.seed,
        log_every=max(1, args.steps // 10),
        callback=lambda s, r: print(f"  step {s:5d}  loss {r['loss']:.3e}  pde {r['pde']:.3e}", flush=True),
    )
    files = save_pinn(res, args.out)
    print(json.dumps(res.to_dict(), indent=2, default=str))
    print(f"wrote {len(files)} files to {args.out}")
    return 0


def cmd_ode(args: argparse.Namespace) -> int:
    from neuroforge.sciml.artifacts import save_ode
    from neuroforge.sciml.ode import fit_trajectory

    print(
        f"fitting a Neural ODE to the {args.system} system ({args.iters} iterations, {args.method}"
        + (", adjoint" if args.adjoint else "")
        + ")"
    )
    fit = fit_trajectory(
        args.system,
        iters=args.iters,
        method=args.method,
        adjoint=args.adjoint,
        hidden=args.hidden,
        noise=args.noise,
        seed=args.seed,
        callback=lambda i, loss: (
            print(f"  iter {i:5d}  loss {loss:.4e}", flush=True)
            if i % max(1, args.iters // 10) == 0
            else None
        ),
    )
    files = save_ode(fit, args.out, args.system)
    print(json.dumps(fit.to_dict(), indent=2))
    print(f"wrote {len(files)} files to {args.out}")
    return 0


def cmd_gnn(args: argparse.Namespace) -> int:
    from neuroforge.graphs import community_graphs, train_graph_classifier, train_node_classifier
    from neuroforge.graphs.datasets import NODE_DATASETS
    from neuroforge.sciml.artifacts import save_gnn

    if args.dataset == "community_graphs":
        res = train_graph_classifier(
            community_graphs(seed=args.seed),
            layer=args.layer,
            hidden=args.hidden,
            depth=args.depth,
            epochs=args.epochs or 60,
            seed=args.seed,
        )
    else:
        data = NODE_DATASETS[args.dataset](seed=args.seed)  # type: ignore[operator]
        res = train_node_classifier(
            data,
            layer=args.layer,
            hidden=args.hidden,
            depth=args.depth,
            epochs=args.epochs or 300,
            seed=args.seed,
        )
    files = save_gnn(res, args.out)
    print(json.dumps(res.metrics, indent=2))
    print(f"wrote {len(files)} files to {args.out}")
    return 0


def cmd_compete(args: argparse.Namespace) -> int:
    from neuroforge.compete import run_competition
    from neuroforge.compete.kaggle import download, find_files, submit_command

    train, test, sample, target, id_col = args.train, args.test, args.sample_submission, args.target, args.id
    if args.kaggle:
        folder = download(args.kaggle, Path(args.out) / "data")
        found = find_files(folder, target)
        train, test, sample = str(found.train), found.test, found.sample
        target, id_col = target or found.target, id_col or found.id_col
        print(
            f"downloaded {args.kaggle}: train={found.train.name} test={getattr(found.test, 'name', None)} "
            f"sample={getattr(found.sample, 'name', None)} target={target}"
        )
    elif train and Path(train).is_dir():
        found = find_files(train, target)
        train, test, sample = str(found.train), test or found.test, sample or found.sample
        target, id_col = target or found.target, id_col or found.id_col
    if not train or not target:
        print("give a train file (or a folder / --kaggle COMPETITION) and --target")
        return 2

    def ev(e: dict) -> None:  # type: ignore[type-arg]
        st = e.get("stage")
        if st == "plan":
            print(f"task {e['task']} | metric {e['metric']['label']} | {e['cv']['note']}")
            print("models: " + ", ".join(m["label"] for m in e["models"]))
        elif st == "fold":
            print(f"   {e['model']:<14} fold {e['fold']}/{e['of']}  {e['score']:.5g}", flush=True)
        elif st == "model_done":
            print(
                f"✔ {e['label']:<36} {e['cv_mean']:.5g} ± {e['cv_std']:.2g}  ({e['seconds']} s)", flush=True
            )
        elif st in ("model_failed", "model_skipped"):
            print(f"✘ {e['model']}: {e.get('error') or e.get('reason')}", flush=True)
        elif st == "tune_trial":
            print(f"   trial {e['trial']}: {e['value']:.5g}{' (pruned)' if e['pruned'] else ''}", flush=True)
        elif st == "ensemble":
            for o in e["options"]:
                print(f"   {o['method']:<34} honest {o['honest']:.5g}")
            print(f"→ chose {e['chosen']['method']}")

    res = run_competition(
        train,
        target,
        test,
        sample,
        metric=args.metric,
        id_col=id_col,
        folds=args.folds,
        cv=args.cv,
        group_col=args.group,
        time_col=args.time,
        models=args.models.split(",") if args.models else None,
        tune_trials=args.tune,
        time_budget=args.budget,
        seed=args.seed,
        fast=args.fast,
        practice=args.practice,
        out_dir=args.out,
        on_event=ev,
    )
    print()
    print(res.summary())
    if res.practice:
        print(res.practice["sentence"])
    for w in res.warnings:
        print("⚠", w)
    if res.submission is not None:
        print(
            f"wrote {Path(args.out) / 'submission.csv'} ({len(res.submission):,} rows; {res.submission_note})"
        )
        if args.kaggle:
            print(
                "submit it yourself with:  " + submit_command(args.kaggle, Path(args.out) / "submission.csv")
            )
    print(f"model card: {Path(args.out) / 'MODEL_CARD.md'}")
    return 0


def cmd_research(args: argparse.Namespace) -> int:
    import io

    import polars as pl

    from neuroforge.agents import AutoResearch
    from neuroforge.copilot import default_llm
    from neuroforge.data.ingest import read_table

    if args.sample:
        from neuroforge.text.datasets import glyphic_translation, support_tickets

        text = glyphic_translation(2400, as_csv=True) if args.sample == "glyphic" else support_tickets(1200)
        df = pl.read_csv(io.StringIO(str(text)))
        name = f"{args.sample}_sample.csv"
    elif args.data:
        df, name = read_table(args.data), Path(args.data).name
    else:
        print("give a data file or --sample glyphic|tickets")
        return 2
    sources = ["playbook", "arxiv", "openalex", "semantic_scholar"] if args.web else []
    sources += [s for s in (args.sources or "").split(",") if s and s not in sources]
    if "playbook" not in sources:
        sources.insert(0, "playbook")
    marks = {
        "analyst": "🔎",
        "research": "📚",
        "planner": "🧭",
        "experimenter": "🧪",
        "critic": "🤔",
        "ensembler": "🤝",
        "evaluator": "✅",
    }

    def ev(e: dict) -> None:  # type: ignore[type-arg]
        st = e.get("stage")
        if st == "thought":
            print(f"{marks.get(e['agent'], '•')} [{e['agent']}] {e['text']}", flush=True)
        elif st == "research" and e.get("status") in ("found", "error"):
            print(
                f"   {e['agent']}: {e.get('count', 0)} results for '{e.get('query')}'"
                if e["status"] == "found"
                else f"   {e['agent']}: unavailable ({e.get('message', '')[:90]})",
                flush=True,
            )
        elif st == "experiment" and e.get("status") == "running":
            print(f"   ▶ {e['label']} (budget {e['budget_s']}s)", flush=True)
        elif st == "experiment" and e.get("status") in ("ok", "failed"):
            print(
                f"     {e['status']}: validation {e.get('primary')!s:.8} in {e.get('seconds')}s {e.get('error', '')}",
                flush=True,
            )

    llm = default_llm() if args.llm else None
    rep = AutoResearch(
        df,
        name=name,
        target=args.target,
        task=args.task,
        source=args.source,
        sources=sources,
        budget_s=args.budget,
        max_rounds=args.rounds,
        seed=args.seed,
        llm=llm,
        on_event=ev,
        out_dir=args.out,
    ).run()
    f = rep.final
    print(
        f"\nfinal system: {f['system']} · test {f['metric']} {f['test'][f['metric']]:.4g}"
        + (f" · baseline {f['baseline']['test'][f['metric']]:.4g}" if "baseline" in f else "")
    )
    print(f"report: {Path(args.out) / 'REPORT.md'}")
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

    rs = sub.add_parser(
        "research", help="agents analyse the data, research what works, experiment, ensemble, report"
    )
    rs.add_argument("data", nargs="?", help="CSV/TSV/Parquet file")
    rs.add_argument("--sample", choices=["glyphic", "tickets"], help="use a built-in synthetic dataset")
    rs.add_argument("--target", help="column to predict (translation: the column to translate into)")
    rs.add_argument(
        "--task", choices=["binary", "multiclass", "regression", "text_classification", "translation"]
    )
    rs.add_argument("--source", help="translation: the column to translate from")
    rs.add_argument("--web", action="store_true", help="also search arXiv, OpenAlex and Semantic Scholar")
    rs.add_argument("--sources", default="", help="comma list, e.g. claude_web (needs ANTHROPIC_API_KEY)")
    rs.add_argument(
        "--llm", action="store_true", help="add Claude as a second critic (needs ANTHROPIC_API_KEY)"
    )
    rs.add_argument("--budget", type=float, default=600, help="total seconds")
    rs.add_argument("--rounds", type=int, default=3)
    rs.add_argument("--seed", type=int, default=0)
    rs.add_argument("--out", default="runs/research")
    rs.set_defaults(fn=cmd_research)

    cp = sub.add_parser(
        "compete", help="competition mode: CV, tuning, ensembling, audit, uncertainty, submission.csv"
    )
    cp.add_argument("train", nargs="?", help="train file, or a folder holding train/test/sample_submission")
    cp.add_argument("--target", help="column to predict (guessed from sample_submission when possible)")
    cp.add_argument("--test", help="test file (no target column)")
    cp.add_argument("--sample-submission", dest="sample_submission", help="sample_submission.csv")
    cp.add_argument("--kaggle", help="download this Kaggle competition first (needs the kaggle CLI + token)")
    cp.add_argument(
        "--metric", help="roc_auc, log_loss, accuracy, f1, qwk, rmse, mae, rmsle, … (default by task)"
    )
    cp.add_argument("--id", help="id column (guessed when omitted)")
    cp.add_argument("--folds", type=int, default=5)
    cp.add_argument("--cv", default="auto", choices=["auto", "kfold", "stratified", "group", "time"])
    cp.add_argument("--group", help="group column for group K-fold")
    cp.add_argument("--time", help="time column for forward-chaining CV")
    cp.add_argument(
        "--models",
        help="comma list from: gbdt, lightgbm, xgboost, catboost, extra_trees, random_forest, linear, nf_mlp",
    )
    cp.add_argument("--tune", type=int, default=0, help="Optuna trials for gradient boosting")
    cp.add_argument("--budget", type=float, default=None, help="time budget in seconds")
    cp.add_argument("--fast", action="store_true", help="only the three fastest models")
    cp.add_argument(
        "--practice",
        type=float,
        default=0.0,
        help="no test file: hide this share of rows as a practice leaderboard",
    )
    cp.add_argument("--seed", type=int, default=0)
    cp.add_argument("--out", default="runs/compete")
    cp.set_defaults(fn=cmd_compete)

    o = sub.add_parser("ops", help="list every op, grouped by category")
    o.set_defaults(fn=cmd_ops)

    pi = sub.add_parser("pinn", help="train a physics-informed neural network on a built-in PDE/ODE")
    pi.add_argument("problem", nargs="?", default="heat_1d")
    pi.add_argument("--list", action="store_true", help="list the built-in problems")
    pi.add_argument("--steps", type=int, default=3000)
    pi.add_argument("--lr", type=float, default=2e-3)
    pi.add_argument("--width", type=int, default=48)
    pi.add_argument("--depth", type=int, default=3)
    pi.add_argument("--fourier", type=int, default=8, help="Fourier features (0 = off)")
    pi.add_argument("--activation", default="Tanh", choices=["Tanh", "Sine", "GELU", "SiLU"])
    pi.add_argument("--resample", default="random", choices=["random", "rar", "fixed"])
    pi.add_argument("--no-adaptive", action="store_true", help="disable adaptive loss weights")
    pi.add_argument("--lbfgs", type=int, default=0, help="L-BFGS iterations after Adam")
    pi.add_argument("--seed", type=int, default=0)
    pi.add_argument("--out", default="runs/pinn")
    pi.set_defaults(fn=cmd_pinn)

    od = sub.add_parser("ode", help="learn a dynamical system's vector field with a Neural ODE")
    od.add_argument(
        "system",
        nargs="?",
        default="lotka_volterra",
        choices=["lotka_volterra", "linear_spiral", "cubic_spiral", "pendulum"],
    )
    od.add_argument("--iters", type=int, default=1500)
    od.add_argument("--method", default="rk4", choices=["euler", "midpoint", "rk4", "dopri5"])
    od.add_argument("--adjoint", action="store_true", help="adjoint gradients (constant memory)")
    od.add_argument("--hidden", type=int, default=64)
    od.add_argument("--noise", type=float, default=0.0, help="observation noise std")
    od.add_argument("--seed", type=int, default=0)
    od.add_argument("--out", default="runs/ode")
    od.set_defaults(fn=cmd_ode)

    gn = sub.add_parser("gnn", help="train a graph neural network (vs an edge-blind MLP baseline)")
    gn.add_argument(
        "dataset", nargs="?", default="community", choices=["community", "karate", "community_graphs"]
    )
    gn.add_argument(
        "--layer",
        default=None,
        choices=["gcn", "sage", "gin", "gat", "mlp"],
        help="default: gcn for node tasks, gin for graph classification",
    )
    gn.add_argument("--hidden", type=int, default=32)
    gn.add_argument("--depth", type=int, default=None)
    gn.add_argument("--epochs", type=int, default=None)
    gn.add_argument("--seed", type=int, default=0)
    gn.add_argument("--out", default="runs/gnn")
    gn.set_defaults(fn=cmd_gnn)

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
    if args.cmd == "gnn":
        graph_task = args.dataset == "community_graphs"
        args.layer = args.layer or ("gin" if graph_task else "gcn")
        args.depth = args.depth or (3 if graph_task else 2)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
