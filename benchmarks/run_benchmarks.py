"""Baseline (gradient boosting) vs NeuroForge-guided model on public datasets bundled with scikit-learn.

    python benchmarks/run_benchmarks.py            # writes benchmarks/RESULTS.md

No downloads are needed. Every number is a mean ± std over seeds; the baseline wins where it wins.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
from sklearn.model_selection import train_test_split

from neuroforge.compiler import compile_graph
from neuroforge.engine.baselines import train_baseline
from neuroforge.engine.metrics import metric_name, predict_logits, score
from neuroforge.engine.trainer import TrainConfig, TrainData, Trainer
from neuroforge.guided import run_guided
from neuroforge.recommender import cnn_graph

SEEDS = (0, 1, 2)


def _frame(name: str) -> tuple[pd.DataFrame, str]:
    loaders = {
        "breast_cancer": load_breast_cancer,
        "wine": load_wine,
        "digits (tabular)": load_digits,
        "diabetes": load_diabetes,
    }
    d = loaders[name](as_frame=True)
    df = d.frame.copy()
    tgt = "target"
    if name in ("breast_cancer", "wine", "digits (tabular)"):
        df[tgt] = "c" + df[tgt].astype(str)
    return df, tgt


def tabular(name: str) -> dict[str, object]:
    df, tgt = _frame(name)
    nn_scores, base_scores, secs = [], [], []
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "d.csv"
            df.to_csv(csv, index=False)
            t = time.time()
            r = run_guided(
                csv, tgt, out_dir=Path(tmp) / "o", epochs=120, seed=seed, export=False, explain_features=False
            )
            secs.append(time.time() - t)
            m = metric_name(r.profile.task or "")
            nn_scores.append(r.test_metrics[m])
            base_scores.append(r.baseline.metrics[m])
    return {
        "dataset": name,
        "task": r.profile.task,
        "rows": len(df),
        "metric": m,
        "baseline": base_scores,
        "neuroforge": nn_scores,
        "secs": secs,
    }


def digits_cnn() -> dict[str, object]:
    d = load_digits()
    x = (d.images / 16.0).astype("float32")[:, None]
    y = d.target.astype("int64")
    nn_scores, base_scores, secs = [], [], []
    for seed in SEEDS:
        xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)
        xtr, xva, ytr, yva = train_test_split(xtr, ytr, test_size=0.15, random_state=seed, stratify=ytr)
        mod = compile_graph(cnn_graph(1, 8, 10, width=16)).build_module()
        t = time.time()
        Trainer(mod, TrainConfig(task="multiclass", epochs=60, lr=3e-3, seed=seed, batch_size=32)).fit(
            TrainData(
                (torch.from_numpy(xtr),),
                torch.from_numpy(ytr),
                (torch.from_numpy(xva),),
                torch.from_numpy(yva),
            )
        )
        secs.append(time.time() - t)
        nn_scores.append(score("multiclass", yte, predict_logits(mod, (torch.from_numpy(xte),)))["accuracy"])
        base = train_baseline(
            xtr.reshape(len(xtr), -1), ytr, xte.reshape(len(xte), -1), yte, "multiclass", seed
        )
        base_scores.append(base.metrics["accuracy"])
    return {
        "dataset": "digits (8x8 images, CNN)",
        "task": "multiclass",
        "rows": len(x),
        "metric": "accuracy",
        "baseline": base_scores,
        "neuroforge": nn_scores,
        "secs": secs,
    }


def fmt(v: list[float]) -> str:
    return f"{np.mean(v):.3f} ± {np.std(v):.3f}"


def main() -> None:
    rows = [tabular(n) for n in ("breast_cancer", "wine", "digits (tabular)", "diabetes")] + [digits_cnn()]
    lines = [
        "# Benchmarks",
        "",
        f"Baseline = scikit-learn HistGradientBoosting. NeuroForge = guided mode (recommended graph, LR finder, early stopping). "
        f"Test-set score, mean ± std over seeds {list(SEEDS)}; CPU only ({torch.__version__}).",
        "",
        "| dataset | task | rows | metric | baseline | NeuroForge | Δ (NF − baseline) | NF time/run |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        delta = np.mean(r["neuroforge"]) - np.mean(r["baseline"])  # type: ignore[arg-type]
        lines.append(
            f"| {r['dataset']} | {r['task']} | {r['rows']} | {r['metric']} | {fmt(r['baseline'])} | {fmt(r['neuroforge'])} | {delta:+.3f} | {np.mean(r['secs']):.1f}s |"
        )  # type: ignore[arg-type]
    lines += [
        "",
        "Small tabular datasets are where gradient boosting is expected to be hard to beat; where it wins, NeuroForge says so in the app.",
    ]
    out = Path(__file__).parent / "RESULTS.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
