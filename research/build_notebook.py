"""Build research/neuroforge_v3_experiments.ipynb (run: python research/build_notebook.py).

The notebook is pre-registered: hypotheses, metrics and decision rules are fixed in the cells below before any
result exists, and every possible verdict (supported, contradicted, no practical difference, inconclusive) is
mapped to a concrete roadmap decision. So a "negative" result is as useful as a "positive" one.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = HERE / "neuroforge_v3_experiments.ipynb"

cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(r"""
# NeuroForge v3 — pre-registered research experiments

This notebook tests the research ideas in the **NeuroForge v3 Blueprint** on public data, so the roadmap is
decided by evidence. It is written to run unattended on another account (Kaggle or Colab) and to hand back one
zip file with every number.

**How to run it on Kaggle (recommended)**
1. *Create → New notebook → File → Import notebook*, upload this file.
2. Right panel → *Settings*: **Internet on**. Accelerator: **GPU T4 x2** or **P100** if available (only experiments
   E8 and E9 use it; CPU works, just slower).
3. Leave `MODE = "standard"` in the next cell (≈ 4–7 hours). Use `"smoke"` first if you want a 5-minute check.
4. Click **Save Version → Save & Run All (Commit)**. It runs in the background; you can close the browser.
5. When it finishes, open the version's **Output** tab and download `neuroforge_research_results.zip`.
   Bring that zip back to this chat.

**Colab:** upload the notebook, *Runtime → Change runtime type → T4 GPU*, *Run all*. Results are in
`/content/nf_research/`; the last cell zips them. Colab may disconnect on long runs: just *Run all* again, it
resumes from the saved results.

## The rules of this study (pre-registration)
* Hypotheses, metrics, thresholds and decision rules below were fixed **before** running. Do not edit them after
  seeing results; if you must, write the change in `DEVIATIONS` so the report shows it.
* Every hypothesis ends in one of four verdicts, and **each verdict has a pre-written decision** for the
  NeuroForge roadmap. A result that goes against the idea is not a failure: it tells us what *not* to build.
  * **SUPPORTED** — the predicted direction, significant after Holm correction, effect above the practical
    threshold.
  * **CONTRADICTED** — the opposite direction is significant.
  * **NO PRACTICAL DIFFERENCE** — not significant and the median effect is inside the equivalence margin.
  * **INCONCLUSIVE** — not enough evidence either way (or the experiment could not run). The decision says what
    to run next.
* Comparisons are **paired** (same datasets, same splits, same seeds). The primary test is a one-sided **sign
  test across datasets** (scale-free, robust), Holm-corrected within each experiment; effect sizes are median relative improvements with bootstrap 95%
  confidence intervals.
* Every score that matters is measured on a **holdout split that no model, ensemble rule or threshold ever saw**.
""")

code(r"""
# ============================== CONFIGURATION (the only cell you may need to edit) ==============================
MODE = "standard"          # "smoke" (≈5 min check) | "standard" (≈4–7 h) | "full" (≈10–12 h, Kaggle limit!)
EXPERIMENTS = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"]
NEUROFORGE_SOURCE = "git+https://github.com/Parag-Pawar2004/neuroforge@ab178667e2a0775e3c34f9d7c88033afde8c68da"  # 2.4.0
MAX_HOURS = {"smoke": 0.5, "standard": 8.0, "full": 11.0}[MODE]   # stop scheduling new work after this
ALPHA = 0.05               # family-wise error rate (Holm)
EQUIVALENCE = 0.005        # |median relative effect| below 0.5% = no practical difference
DEVIATIONS = []            # write any change to the pre-registered plan here, e.g. ["E4: 10 trials instead of 20"]

PRESET = {
    "smoke":    dict(seeds=[0],       max_rows=1500,  folds=3, tune_trials=3,  models=["gbdt", "extra_trees", "linear", "nf_mlp"],
                     pinn_steps=300,  pinn_seeds=[0], datasets="offline", run_budget=240),
    "standard": dict(seeds=[0, 1],    max_rows=20000, folds=5, tune_trials=20, models=None,
                     pinn_steps=4000, pinn_seeds=[0, 1, 2], datasets="core", run_budget=1500),
    "full":     dict(seeds=[0, 1, 2], max_rows=50000, folds=5, tune_trials=40, models=None,
                     pinn_steps=8000, pinn_seeds=[0, 1, 2, 3, 4], datasets="all", run_budget=2400),
}[MODE]
print(MODE, PRESET)
""")

code(r"""
# ============================== INSTALL ==============================
import importlib, os, subprocess, sys
def pip(*args):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], capture_output=True, text=True)
    return r.returncode == 0, (r.stderr or r.stdout)[-400:]

INSTALL_LOG = {}
if os.environ.get("NF_SKIP_INSTALL") != "1":
    INSTALL_LOG["neuroforge"] = pip(f"neuroforge[hpo] @ {NEUROFORGE_SOURCE}")
    for pkg in ["lightgbm", "xgboost", "catboost", "scipy", "matplotlib"]:
        if importlib.util.find_spec(pkg) is None:
            INSTALL_LOG[pkg] = pip(pkg)
    if "E8" in EXPERIMENTS and MODE != "smoke":
        INSTALL_LOG["tabpfn"] = pip("tabpfn")     # optional: E8 reports 'not run' if it cannot load
        INSTALL_LOG["tabicl"] = pip("tabicl")     # optional
for k, (ok, msg) in INSTALL_LOG.items():
    print(f"{k:12s} {'ok' if ok else 'FAILED: ' + msg}")
import neuroforge
print("neuroforge", neuroforge.__version__)
""")

code(r"""
# ============================== IMPORTS, ENVIRONMENT, RESUMABLE RESULT STORE ==============================
import json, math, platform, random, time, traceback, warnings, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")

from neuroforge.compete import run_competition, get_metric
from neuroforge.compete.ensemble import build_blend, apply_blend
from neuroforge.compete import analysis as nfa

OUT = Path("/kaggle/working/nf_research") if Path("/kaggle/working").exists() else Path("nf_research")
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()

def hours():
    return (time.time() - T0) / 3600

class Store:
    # One JSON line per finished unit of work, so a restarted notebook skips what is done.
    def __init__(self, path):
        self.path = Path(path); self.rows = []
        if self.path.exists():
            self.rows = [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]
    def done(self, key):
        return any(r.get("key") == key for r in self.rows)
    def add(self, row):
        self.rows.append(row)
        with self.path.open("a") as f:
            f.write(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    def get(self, exp):
        return [r for r in self.rows if r.get("exp") == exp]

STORE = Store(OUT / "results.jsonl")

def env_info():
    import torch
    info = {"python": platform.python_version(), "platform": platform.platform(), "cpus": os.cpu_count(),
            "torch": torch.__version__, "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "neuroforge": neuroforge.__version__, "mode": MODE, "preset": PRESET, "deviations": DEVIATIONS,
            "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    for p in ["sklearn", "lightgbm", "xgboost", "catboost", "optuna", "tabpfn", "tabicl"]:
        try:
            info[p] = importlib.import_module(p).__version__
        except Exception:
            info[p] = None
    return info

ENV = env_info()
(OUT / "environment.json").write_text(json.dumps(ENV, indent=2))
print(json.dumps(ENV, indent=2))
""")

md(r"""
## Datasets

Public OpenML tabular datasets that appear in standard benchmark suites (OpenML-CC18 and the tabular-benchmark
literature), covering binary, multiclass and regression tasks from under a thousand to tens of thousands of rows.
Large datasets are subsampled to `max_rows` (stratified for classification). If OpenML is unreachable, the
notebook falls back to scikit-learn's bundled datasets and says so in the report.

Primary metric per task (fixed): **binary → ROC AUC**, **multiclass → log loss**, **regression → RMSE**.
""")

code(r"""
# ============================== DATASETS ==============================
from sklearn.datasets import fetch_openml, load_breast_cancer, load_wine, load_digits, load_diabetes

OPENML = [  # (name, OpenML data id, expected task)
    ("credit-g", 31, "binary"), ("diabetes", 37, "binary"), ("spambase", 44, "binary"),
    ("banknote", 1462, "binary"), ("blood-transfusion", 1464, "binary"), ("phoneme", 1489, "binary"),
    ("qsar-biodeg", 1494, "binary"), ("kc1", 1067, "binary"), ("churn", 40701, "binary"),
    ("phishing", 4534, "binary"), ("adult", 1590, "binary"), ("bank-marketing", 1461, "binary"),
    ("electricity", 151, "binary"),
    ("vehicle", 54, "multiclass"), ("car", 40975, "multiclass"), ("cmc", 23, "multiclass"),
    ("wall-robot-navigation", 1497, "multiclass"), ("texture", 40499, "multiclass"), ("satimage", 182, "multiclass"),
    ("letter", 6, "multiclass"),
    ("houses", 537, "regression"), ("kin8nm", 189, "regression"), ("elevators", 216, "regression"),
    ("wine-quality", 287, "regression"), ("space-ga", 507, "regression"), ("diamonds", 42225, "regression"),
]
CORE = {"credit-g", "diabetes", "spambase", "banknote", "phoneme", "qsar-biodeg", "kc1", "churn", "phishing", "adult",
        "vehicle", "car", "cmc", "wall-robot-navigation", "satimage",
        "houses", "kin8nm", "elevators", "wine-quality", "space-ga"}

def _offline():
    out = []
    for name, loader in [("breast-cancer", load_breast_cancer), ("wine", load_wine), ("digits", load_digits), ("diabetes-reg", load_diabetes)]:
        b = loader(as_frame=True); df = b.frame.copy()
        if name != "diabetes-reg":
            df["target"] = df["target"].astype(str)
        out.append((name, df, "target", "regression" if name == "diabetes-reg" else ("binary" if name == "breast-cancer" else "multiclass")))
    return out

def subsample(df, target, task, n, seed=0):
    if len(df) <= n:
        return df.reset_index(drop=True)
    if task == "regression":
        return df.sample(n, random_state=seed).reset_index(drop=True)
    frac = n / len(df)
    return df.groupby(target).sample(frac=frac, random_state=seed).reset_index(drop=True)

def load_datasets():
    loaded, failed = [], []
    if PRESET["datasets"] == "offline":
        return [(n, subsample(d, t, k, PRESET["max_rows"]), t, k) for n, d, t, k in _offline()], failed, "offline"
    for name, did, task in OPENML:
        if PRESET["datasets"] == "core" and name not in CORE:
            continue
        try:
            b = fetch_openml(data_id=did, as_frame=True, parser="auto")
            df = b.frame.copy()
            target = b.target.name if hasattr(b.target, "name") and b.target.name in df.columns else b.target_names[0]
            df = df[df[target].notna()]
            if task != "regression":
                df[target] = df[target].astype(str)
            for c in df.columns:
                if str(df[c].dtype) == "category":
                    df[c] = df[c].astype("object")
            loaded.append((name, subsample(df, target, task, PRESET["max_rows"]), target, task))
            print(f"✓ {name:24s} {len(df):>7,} rows → {min(len(df), PRESET['max_rows']):>6,}  {df.shape[1]-1:>4} features  {task}")
        except Exception as exc:
            failed.append({"name": name, "id": did, "error": f"{type(exc).__name__}: {exc}"[:200]})
            print(f"✗ {name}: {exc}")
    if len(loaded) < 4:
        print("OpenML unavailable: falling back to scikit-learn's bundled datasets")
        return [(n, subsample(d, t, k, PRESET["max_rows"]), t, k) for n, d, t, k in _offline()], failed, "offline-fallback"
    return loaded, failed, "openml"

DATASETS, FAILED, DATA_SOURCE = load_datasets()
print(len(DATASETS), "datasets from", DATA_SOURCE, "|", len(FAILED), "failed")
""")

md(r"""
## Statistics and verdicts (fixed in advance)

For a comparison "A is better than B" on one dataset, the effect is the **relative improvement**
`d = s·(score_A − score_B) / |score_B|`, with `s = +1` when higher is better and `−1` otherwise, averaged over seeds.
Across datasets: one-sided **sign test** (ties |d| < 1e-4 dropped), **Holm** correction within each experiment (E1…E10),
median `d` with a bootstrap 95% CI. Verdict rules are in `verdict()` below.
""")

code(r"""
# ============================== STATISTICS ==============================
def rel(a, b, gib):
    s = 1.0 if gib else -1.0
    return s * (a - b) / (abs(b) + 1e-12)

def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    r = np.random.default_rng(seed)
    m = np.median(r.choice(x, (n, len(x))), axis=1)
    return (float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)))

def sign_test(d, tie=1e-4):
    d = np.asarray(d, float)
    w, l = int((d > tie).sum()), int((d < -tie).sum())
    n = w + l
    p_gt = stats.binomtest(w, n, 0.5, alternative="greater").pvalue if n else 1.0
    p_lt = stats.binomtest(l, n, 0.5, alternative="greater").pvalue if n else 1.0
    return w, l, len(d) - n, float(p_gt), float(p_lt)

def per_dataset(df, f):
    # mean over seeds of f(row) per dataset
    vals = {}
    for _, r in (df.iterrows() if hasattr(df, 'iterrows') else enumerate(df)):
        v = f(r)
        if v is not None and v == v:
            vals.setdefault(r["dataset"], []).append(v)
    return {k: float(np.mean(v)) for k, v in vals.items()}

HYPS = {}   # filled by each experiment: name -> dict

def register(name, title, d, min_effect=0.0, min_n=5, note=""):
    d = [float(x) for x in d if x == x]
    w, l, t, p_gt, p_lt = sign_test(d)
    HYPS[name] = {"title": title, "n": len(d), "wins": w, "losses": l, "ties": t, "p_greater": p_gt, "p_less": p_lt,
                  "median": float(np.median(d)) if d else float("nan"), "ci": boot_ci(d), "min_effect": min_effect,
                  "min_n": min_n, "note": note, "kind": "comparison"}

def register_rate(name, title, successes, total, needed, note="", n_datasets=None, min_n=5):
    # proportion-style hypothesis: SUPPORTED if the share meets the pre-registered bar (needs >= min_n datasets)
    share = successes / total if total else float("nan")
    HYPS[name] = {"title": title, "n": total, "successes": successes, "share": share, "needed": needed, "note": note,
                  "kind": "rate", "n_datasets": total if n_datasets is None else n_datasets, "min_n": min_n}

def verdicts():
    import re
    comp = [k for k, h in HYPS.items() if h["kind"] == "comparison" and h["n"] >= h["min_n"]]
    adj = {}
    for fam in sorted({re.match(r"H\d+", k).group(0) for k in comp}):   # Holm step-down within each experiment
        ps = sorted((min(HYPS[k]["p_greater"], HYPS[k]["p_less"]), k) for k in comp if re.match(r"H\d+", k).group(0) == fam)
        running = 0.0
        for i, (p, k) in enumerate(ps):
            running = max(running, min(1.0, (len(ps) - i) * p))
            adj[k] = running
    for k, h in HYPS.items():
        if h["kind"] == "rate":
            if not h["n"] or h["n_datasets"] < h["min_n"]:
                h["verdict"] = "INCONCLUSIVE"
            else:
                h["verdict"] = "SUPPORTED" if h["share"] >= h["needed"] else "NOT SUPPORTED"
            continue
        if h["n"] < h["min_n"]:
            h["verdict"], h["p_holm"] = "INCONCLUSIVE", None
            continue
        h["p_holm"] = adj[k]
        if h["p_greater"] <= h["p_less"] and adj[k] < ALPHA and h["median"] > h["min_effect"]:
            h["verdict"] = "SUPPORTED"
        elif h["p_less"] < h["p_greater"] and adj[k] < ALPHA:
            h["verdict"] = "CONTRADICTED"
        elif abs(h["median"]) < EQUIVALENCE and (h["ci"][0] != h["ci"][0] or (h["ci"][0] > -EQUIVALENCE * 2 and h["ci"][1] < EQUIVALENCE * 2)):
            h["verdict"] = "NO PRACTICAL DIFFERENCE"
        else:
            h["verdict"] = "INCONCLUSIVE"
    return HYPS
""")

md(r"""
## Shared protocol (feeds E1–E5 and E10)

For every dataset and seed: a stratified **80/20 holdout split**; NeuroForge Competition mode runs on the 80%
(K-fold out-of-fold training of the whole model zoo, Optuna tuning of gradient boosting, audit, ensemble
selection, conformal calibration) and predicts the 20%. Only then are the holdout labels used, to score every
model and every combination rule.
""")

code(r"""
# ============================== SHARED PROTOCOL ==============================
from sklearn.model_selection import train_test_split

def outer_split(df, target, task, seed):
    strat = df[target] if task != "regression" and df[target].value_counts().min() >= 2 else None
    tr, ho = train_test_split(df, test_size=0.2, random_state=1000 + seed, stratify=strat)
    return tr.reset_index(drop=True), ho.reset_index(drop=True)

def encode_holdout(res, ho, target):
    if res.task == "regression":
        return pd.to_numeric(ho[target]).to_numpy(float), np.ones(len(ho), bool)
    idx = {c: i for i, c in enumerate(res.classes)}
    mapped = ho[target].astype(str).map(idx)
    keep = mapped.notna().to_numpy()
    return mapped.fillna(-1).to_numpy(int), keep

def protocol(name, df, target, task, seed):
    key = f"P|{name}|{seed}"
    if STORE.done(key):
        return
    tr, ho = outer_split(df, target, task, seed)
    t0 = time.time()
    res = run_competition(tr, target, ho.drop(columns=[target]), models=PRESET["models"], folds=PRESET["folds"],
                          tune_trials=PRESET["tune_trials"], time_budget=PRESET["run_budget"], seed=seed)
    m = res.metric
    y_ho, keep = encode_holdout(res, ho, target)
    y_ho = y_ho[keep]
    raw = res.raw
    K = max(len(res.classes), 1)
    hold = {k: m(y_ho, v[keep]) for k, v in raw["test"].items()}
    cvm = {b.name: b.mean for b in res.leaderboard if b.folds}
    secs = {b.name: b.seconds for b in res.leaderboard}
    best_cv = max(cvm, key=lambda k: m.sign() * cvm[k])
    win, opts = build_blend(raw["oof"], raw["y"], m, res.task, K, raw["mask"], seed)
    rules = {}
    for o in opts:
        pred = apply_blend(o, raw["test"], res.task, K)
        rules[o.method] = {"holdout": m(y_ho, pred[keep]), "honest": o.honest, "oof": o.oof_score}
    # conformal coverage on the holdout
    u, final = res.uncertainty, res.test_pred[keep]
    if res.task == "regression":
        cov = float(np.mean(np.abs(y_ho - final) <= u["half_width"])); size = 2 * u["half_width"]
    else:
        sets = final >= u["threshold"]
        cov = float(np.mean(sets[np.arange(len(y_ho)), y_ho])); size = float(sets.sum(1).mean())
    names = [k for k in hold if k in cvm]
    rho = float(stats.spearmanr([cvm[k] for k in names], [hold[k] for k in names]).statistic) if len(names) >= 3 else float("nan")
    row = {"key": key, "exp": "P", "dataset": name, "seed": seed, "task": res.task, "metric": m.name,
           "gib": m.greater_is_better, "n_train": len(tr), "n_holdout": int(keep.sum()), "cv": cvm, "holdout": hold,
           "seconds": secs, "best_cv": best_cv, "rules": rules, "chosen": win.method,
           "chosen_holdout": rules[win.method]["holdout"], "coverage": cov, "set_size_or_width": size,
           "target_coverage": u["target_coverage"], "spearman_cv_holdout": rho,
           "shift_auc": (res.audit.get("shift") or {}).get("auc"), "tuning": (res.tuning or {}).get("best_value"),
           "wall_s": time.time() - t0}
    STORE.add(row)
    print(f"{name:24s} seed {seed}  {m.name} holdout chosen={row['chosen_holdout']:.4f} ({win.method}) "
          f"best-single({best_cv})={hold[best_cv]:.4f}  coverage={cov:.3f}  {row['wall_s']:.0f}s")

if any(e in EXPERIMENTS for e in ["E1", "E2", "E3", "E4", "E5", "E10"]):
    for seed in PRESET["seeds"]:
        for name, df, target, task in DATASETS:
            if hours() > MAX_HOURS:
                print("time budget reached: stopping the protocol loop (results so far are kept)"); break
            try:
                protocol(name, df, target, task, seed)
            except Exception as exc:
                STORE.add({"key": f"P|{name}|{seed}", "exp": "P", "dataset": name, "seed": seed, "error": f"{type(exc).__name__}: {exc}"[:300]})
                print(f"✗ {name} seed {seed}: {exc}")
P = pd.DataFrame([r for r in STORE.get("P") if "error" not in r])
print(len(P), "protocol runs")
""")

md(r"""
## E1 — Do honest ensembles beat the best single model?

**Hypothesis H1.** The combination rule NeuroForge picks by its *honest* (cross-fitted) score scores better on the
holdout than simply taking the model with the best CV score. **Metric:** holdout primary metric.
**Bar:** SUPPORTED needs a significant sign test (Holm) and a median relative gain > 0.1%.

**H1b.** Stacking beats Caruana ensemble selection on the holdout (two-sided interest; reported for design).

| Verdict | Decision for NeuroForge |
|---|---|
| SUPPORTED | Keep ensembling **on by default** in Competition mode and the Assistant. |
| CONTRADICTED | Default to the **best single model**; keep ensembles behind an option, and investigate overfitting of the blend. |
| NO PRACTICAL DIFFERENCE | Default to the best single model (simpler, faster, easier to export); offer ensembles for competitions. |
| INCONCLUSIVE | Keep the current behaviour; rerun with `MODE="full"` (more datasets and seeds). |
""")

code(r"""
if "E1" in EXPERIMENTS and len(P):
    d1 = per_dataset(P, lambda r: rel(r["chosen_holdout"], r["holdout"][r["best_cv"]], r["gib"]))
    register("H1", "Honest ensemble choice beats best single model (holdout)", d1.values(), min_effect=0.001)
    d1b = per_dataset(P, lambda r: rel(r["rules"]["stacking (level-2 linear model)"]["holdout"], r["rules"]["ensemble selection (Caruana)"]["holdout"], r["gib"])
                      if "stacking (level-2 linear model)" in r["rules"] and "ensemble selection (Caruana)" in r["rules"] else None)
    register("H1b", "Stacking beats Caruana selection (holdout)", d1b.values())
    E1 = pd.DataFrame({"dataset": list(d1), "relative_gain_vs_best_single": list(d1.values())}).sort_values("relative_gain_vs_best_single")
    display(E1) if "display" in globals() else print(E1)
    print(P["chosen"].value_counts())
""")

md(r"""
## E2 — Is the honest score a better forecast of unseen data?

**Hypothesis H2.** For the chosen rule, the honest (cross-fitted) estimate is **closer to the holdout score** than
the usual in-sample out-of-fold estimate. Effect = reduction in absolute error.

| Verdict | Decision |
|---|---|
| SUPPORTED | Keep cross-fitted ("honest") scores as the headline number everywhere (UI, model card). |
| CONTRADICTED / NO PRACTICAL DIFFERENCE | Drop cross-fitting (saves time); report plain OOF scores with a selection-bias note. |
| INCONCLUSIVE | Keep honest scores (conservative), rerun in full mode. |
""")

code(r"""
if "E2" in EXPERIMENTS and len(P):
    def e2(r):
        x = r["rules"][r["chosen"]]
        return (abs(x["oof"] - x["holdout"]) - abs(x["honest"] - x["holdout"])) / (abs(x["holdout"]) + 1e-12)
    d2 = per_dataset(P, e2)
    register("H2", "Honest estimate is closer to holdout than in-sample OOF", d2.values(), min_effect=0.0)
    print(pd.Series(d2).describe())
""")

md(r"""
## E3 — Trees vs the NeuroForge neural network on tabular data (replication)

**Hypothesis H3** (replicating Grinsztajn et al., NeurIPS 2022). The best tree model (chosen by CV among GBDT,
LightGBM, XGBoost, CatBoost, extra trees, random forest) beats the NeuroForge MLP on the holdout on most datasets.

| Verdict | Decision |
|---|---|
| SUPPORTED | Keep trees as the **default first model** and the honest baseline in Guided mode; the MLP is for learning and for exports. |
| CONTRADICTED | Promote the compiled MLP to the default tabular model and give it more of the tuning budget. |
| NO PRACTICAL DIFFERENCE | Default to trees (faster, need less tuning); keep the MLP in every ensemble for diversity. |
| INCONCLUSIVE | Keep trees as default; add the MLP to ensembles; rerun in full mode. |
""")

code(r"""
TREES = ["gbdt", "gbdt_tuned", "lightgbm", "xgboost", "catboost", "extra_trees", "random_forest"]
if "E3" in EXPERIMENTS and len(P):
    def e3(r):
        trees = [k for k in TREES if k in r["cv"] and k in r["holdout"]]
        if not trees or "nf_mlp" not in r["holdout"]:
            return None
        best = max(trees, key=lambda k: (1 if r["gib"] else -1) * r["cv"][k])
        return rel(r["holdout"][best], r["holdout"]["nf_mlp"], r["gib"])
    d3 = per_dataset(P, e3)
    register("H3", "Best tree model beats the NeuroForge MLP (holdout)", d3.values(), min_effect=0.001)
    print(pd.Series(d3).sort_values())
""")

md(r"""
## E4 — Is hyperparameter tuning worth its cost?

**Hypothesis H4.** Optuna-tuned gradient boosting (TPE + median pruning, `tune_trials` trials) beats default
gradient boosting on the holdout. Cost is reported as the time ratio.

| Verdict | Decision |
|---|---|
| SUPPORTED | Turn tuning **on by default** in Competition mode (with the measured trial count); show the expected gain in the plan card. |
| CONTRADICTED / NO PRACTICAL DIFFERENCE | Keep tuning **off by default** (defaults are good enough); spend the budget on more diverse models instead. |
| INCONCLUSIVE | Keep it opt-in; rerun with more trials (`full`). |
""")

code(r"""
if "E4" in EXPERIMENTS and len(P):
    d4 = per_dataset(P, lambda r: rel(r["holdout"]["gbdt_tuned"], r["holdout"]["gbdt"], r["gib"]) if "gbdt_tuned" in r["holdout"] and "gbdt" in r["holdout"] else None)
    cost = per_dataset(P, lambda r: (r["seconds"].get("gbdt_tuned", 0) + 0.0) / max(r["seconds"].get("gbdt", 1e-9), 1e-9) if "gbdt_tuned" in r["seconds"] else None)
    register("H4", "Optuna-tuned GBDT beats default GBDT (holdout)", d4.values(), min_effect=0.001,
             note=f"median time ratio tuned/default (CV fits only) = {np.median(list(cost.values())) if cost else float('nan'):.2f}")
    print(pd.Series(d4).describe())
""")

md(r"""
## E5 — Does conformal uncertainty keep its promise?

**Hypothesis H5.** With α = 0.1, the out-of-fold conformal intervals (regression) and prediction sets
(classification) cover the true holdout value **87–93%** of the time on at least **80%** of datasets.

| Verdict | Decision |
|---|---|
| SUPPORTED | Show conformal intervals/sets by default in the Assistant, model card and served predictions. |
| NOT SUPPORTED | Keep them but label as approximate; investigate per-task (likely class imbalance or shift) and add Mondrian (per-class) conformal. |
| INCONCLUSIVE | Keep as is; rerun with more datasets. |
""")

code(r"""
if "E5" in EXPERIMENTS and len(P):
    c5 = per_dataset(P, lambda r: r["coverage"])
    ok = sum(1 for v in c5.values() if 0.87 <= v <= 0.93)
    register_rate("H5", "Conformal coverage within 87–93% (α=0.1)", ok, len(c5), 0.8,
                  note=f"median coverage {np.median(list(c5.values())) if c5 else float('nan'):.3f}")
    print(pd.Series(c5).sort_values())
""")

md(r"""
## E6 — Can NeuroForge find mislabeled rows, and does cleaning help?

We flip **5%** of training labels (classification datasets) and run Competition mode with the fast zoo.
**H6a.** The label-issue detector's precision is **≥ 0.5** on the median dataset (chance would be 0.05).
**H6b.** Removing the flagged rows and retraining improves the holdout score (sign test).

| Verdict | Decision |
|---|---|
| H6a SUPPORTED | Promote the detector: show flagged rows in a review table with one-click exclusion. |
| H6a NOT SUPPORTED | Keep it as a soft warning only; investigate per-class thresholds (confident learning's full joint). |
| H6b SUPPORTED | Offer **"clean and retrain"** as a suggested next step after an audit. |
| H6b CONTRADICTED / NO DIFFERENCE | Never auto-remove rows; only flag them for human review. |
""")

code(r"""
FAST = ["gbdt", "extra_trees", "linear"]
if "E6" in EXPERIMENTS:
    for seed in PRESET["seeds"]:
        for name, df, target, task in DATASETS:
            key = f"E6|{name}|{seed}"
            if task == "regression" or STORE.done(key) or hours() > MAX_HOURS:
                continue
            try:
                tr, ho = outer_split(df, target, task, seed)
                rng = np.random.default_rng(seed)
                y = tr[target].astype(str).to_numpy().copy()
                classes = np.unique(y)
                flip = rng.choice(len(y), max(1, int(0.05 * len(y))), replace=False)
                for i in flip:
                    y[i] = rng.choice(classes[classes != y[i]])
                noisy = tr.copy(); noisy[target] = y
                kw = dict(models=FAST, folds=PRESET["folds"], seed=seed, time_budget=PRESET["run_budget"])
                r1 = run_competition(noisy, target, ho.drop(columns=[target]), **kw)
                li = nfa.label_issues(r1.raw["y"], r1.oof, r1.raw["mask"], limit=10**9)
                flagged = set(li["rows"]); flipped = set(flip.tolist())
                prec = len(flagged & flipped) / len(flagged) if flagged else float("nan")
                recall = len(flagged & flipped) / len(flipped)
                m = r1.metric
                y_ho, keep = encode_holdout(r1, ho, target)
                s_noisy = m(y_ho[keep], r1.test_pred[keep])
                clean = noisy.drop(index=sorted(flagged)).reset_index(drop=True) if flagged else noisy
                r2 = run_competition(clean, target, ho.drop(columns=[target]), **kw)
                y2, keep2 = encode_holdout(r2, ho, target)
                s_clean = m(y2[keep2], r2.test_pred[keep2])
                STORE.add({"key": key, "exp": "E6", "dataset": name, "seed": seed, "precision": prec, "recall": recall,
                           "flagged": len(flagged), "flipped": len(flipped), "noisy": s_noisy, "clean": s_clean, "gib": m.greater_is_better})
                print(f"{name:24s} seed {seed} precision {prec:.2f} recall {recall:.2f}  holdout noisy {s_noisy:.4f} → cleaned {s_clean:.4f}")
            except Exception as exc:
                STORE.add({"key": key, "exp": "E6", "dataset": name, "seed": seed, "error": str(exc)[:300]}); print("✗", name, exc)
    E6 = pd.DataFrame([r for r in STORE.get("E6") if "error" not in r])
    if len(E6):
        pr = per_dataset(E6, lambda r: r["precision"])
        register_rate("H6a", "Label-issue precision ≥ 0.5 (median dataset)", int(np.median(list(pr.values())) >= 0.5) if pr else 0, 1 if pr else 0, 1.0, n_datasets=len(pr),
                      note=f"median precision {np.median(list(pr.values())):.3f}, median recall {np.median(list(per_dataset(E6, lambda r: r['recall']).values())):.3f} over {len(pr)} datasets")
        register("H6b", "Cleaning flagged rows improves holdout", per_dataset(E6, lambda r: rel(r["clean"], r["noisy"], r["gib"])).values(), min_effect=0.0)
""")

md(r"""
## E7 — Does the shift detector see trouble before the leaderboard does?

For each dataset we make two holdouts: a **random** 20% and a **shifted** 20% (the rows with the largest values of
one numeric feature). **H7a.** Adversarial AUC is higher for the shifted holdout on ≥ 90% of datasets.
**H7b.** The CV→holdout error is larger under shift (sign test). **H7c.** Across all runs, adversarial AUC
correlates with the CV→holdout error (Spearman ρ > 0.3).

| Verdict | Decision |
|---|---|
| H7a+H7c SUPPORTED | Make the shift check a **blocking warning** in the plan card and suggest adversarial-weighted or time-based CV. |
| H7a SUPPORTED, H7c NOT | Keep the warning but do not claim it predicts the size of the error. |
| H7a NOT SUPPORTED | Rework the detector (per-feature tests, more trees) before showing it to users. |
""")

code(r"""
if "E7" in EXPERIMENTS:
    for seed in PRESET["seeds"][:1] if MODE != "full" else PRESET["seeds"]:
        for name, df, target, task in DATASETS:
            key = f"E7|{name}|{seed}"
            if STORE.done(key) or hours() > MAX_HOURS:
                continue
            try:
                num = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 20]
                if not num:
                    continue
                col = max(num, key=lambda c: df[c].nunique())
                cut = df[col].quantile(0.8)
                shifted_ho, shifted_tr = df[df[col] > cut].reset_index(drop=True), df[df[col] <= cut].reset_index(drop=True)
                rand_tr, rand_ho = outer_split(df, target, task, seed)
                out = {"key": key, "exp": "E7", "dataset": name, "seed": seed, "feature": col}
                for tag, (tr, ho) in {"random": (rand_tr, rand_ho), "shifted": (shifted_tr, shifted_ho)}.items():
                    r = run_competition(tr, target, ho.drop(columns=[target]), models=FAST, folds=PRESET["folds"], seed=seed, time_budget=PRESET["run_budget"])
                    y_ho, keep = encode_holdout(r, ho, target)
                    h = r.metric(y_ho[keep], r.test_pred[keep])
                    out[tag] = {"auc": r.audit["shift"]["auc"], "cv": r.blend.honest, "holdout": h,
                                "gap": abs(h - r.blend.honest) / (abs(r.blend.honest) + 1e-12)}
                STORE.add(out)
                print(f"{name:24s} adversarial AUC random {out['random']['auc']:.2f} vs shifted {out['shifted']['auc']:.2f};  gap {out['random']['gap']:.3f} vs {out['shifted']['gap']:.3f}")
            except Exception as exc:
                STORE.add({"key": key, "exp": "E7", "dataset": name, "seed": seed, "error": str(exc)[:300]}); print("✗", name, exc)
    E7 = [r for r in STORE.get("E7") if "error" not in r]
    if E7:
        register_rate("H7a", "Adversarial AUC higher under shift", sum(r["shifted"]["auc"] > r["random"]["auc"] for r in E7), len(E7), 0.9)
        register("H7b", "CV→holdout error larger under shift", [r["shifted"]["gap"] - r["random"]["gap"] for r in E7], min_effect=0.0)
        aucs = [r[t]["auc"] for r in E7 for t in ("random", "shifted")]; gaps = [r[t]["gap"] for r in E7 for t in ("random", "shifted")]
        rho = float(stats.spearmanr(aucs, gaps).statistic) if len(aucs) >= 6 else float("nan")
        register_rate("H7c", "Adversarial AUC correlates with CV error (ρ > 0.3)", int(rho > 0.3) if rho == rho else 0, 1 if rho == rho else 0, 1.0, note=f"Spearman ρ = {rho:.3f}", n_datasets=len(E7))
""")

md(r"""
## E8 — Tabular foundation models vs the NeuroForge zoo (small data)

On datasets with ≤ 10,000 training rows, ≤ 100 features and ≤ 10 classes, **TabPFN** (and **TabICL** if it installs)
is fit on the same 80% split and scored on the same holdout as E1.
**H8.** The foundation model beats NeuroForge's chosen ensemble on the holdout (sign test).
License note: newer TabPFN weights carry non-commercial or commercial-license terms; this experiment only measures
accuracy. The integration decision must respect the license of the exact version.

| Verdict | Decision |
|---|---|
| SUPPORTED | Add the foundation model to the zoo as an **opt-in member with a license prompt**, and default it on for small data where the license allows. |
| NO PRACTICAL DIFFERENCE | Add it only as an ensemble member (diversity), not a default. |
| CONTRADICTED | Do not integrate now; revisit with the next model release. |
| INCONCLUSIVE / not run | Rerun on a GPU account; check the package's licence and download terms. |
""")

code(r"""
def fm_models():
    out = {}
    try:
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        out["tabpfn"] = (TabPFNClassifier, TabPFNRegressor)
    except Exception as exc:
        print("TabPFN unavailable:", exc)
    try:
        from tabicl import TabICLClassifier
        out["tabicl"] = (TabICLClassifier, None)
    except Exception as exc:
        print("TabICL unavailable:", exc)
    return out

def to_numeric(tr, ho, target):
    X1, X2 = tr.drop(columns=[target]).copy(), ho.drop(columns=[target]).copy()
    for c in X1.columns:
        if not pd.api.types.is_numeric_dtype(X1[c]):
            cats = pd.Categorical(pd.concat([X1[c], X2[c]]).astype(str)).categories
            X1[c] = pd.Categorical(X1[c].astype(str), categories=cats).codes
            X2[c] = pd.Categorical(X2[c].astype(str), categories=cats).codes
    return X1.astype(float).to_numpy(), X2.astype(float).to_numpy()

if "E8" in EXPERIMENTS and MODE != "smoke":
    import torch
    FMS = fm_models()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cap = 10000 if dev == "cuda" else 3000
    for seed in PRESET["seeds"]:
        for name, df, target, task in DATASETS:
            key = f"E8|{name}|{seed}"
            if STORE.done(key) or hours() > MAX_HOURS or not FMS:
                continue
            prow = next((r for r in STORE.get("P") if r.get("dataset") == name and r.get("seed") == seed and "error" not in r), None)
            if prow is None or df.shape[1] - 1 > 100 or (task != "regression" and df[target].nunique() > 10):
                continue
            tr, ho = outer_split(df, target, task, seed)
            if len(tr) > cap:
                tr = subsample(tr, target, task, cap, seed)
            m = get_metric(prow["metric"], task)
            X1, X2 = to_numeric(tr, ho, target)
            out = {"key": key, "exp": "E8", "dataset": name, "seed": seed, "gib": m.greater_is_better,
                   "nf_chosen": prow["chosen_holdout"], "nf_best_single": prow["holdout"][prow["best_cv"]], "fm": {}}
            for fname, (C, R) in FMS.items():
                try:
                    t0 = time.time()
                    if task == "regression":
                        if R is None:
                            continue
                        mdl = R(device=dev); mdl.fit(X1, pd.to_numeric(tr[target]).to_numpy(float))
                        score = m(pd.to_numeric(ho[target]).to_numpy(float), mdl.predict(X2))
                    else:
                        classes = sorted(map(str, df[target].unique()))
                        y1 = tr[target].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()
                        y2 = ho[target].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()
                        mdl = C(device=dev) if "device" in C.__init__.__code__.co_varnames else C(); mdl.fit(X1, y1)
                        p = np.zeros((len(X2), len(classes))); pr = mdl.predict_proba(X2); p[:, np.asarray(mdl.classes_, int)] = pr
                        score = m(y2, p)
                    out["fm"][fname] = {"score": float(score), "seconds": time.time() - t0}
                except Exception as exc:
                    out["fm"][fname] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
            STORE.add(out)
            print(name, seed, {k: (round(v["score"], 4) if "score" in v else v["error"][:60]) for k, v in out["fm"].items()}, "NeuroForge", round(out["nf_chosen"], 4))
    E8 = [r for r in STORE.get("E8") if "error" not in r]
    for fname in ["tabpfn", "tabicl"]:
        rows = [r for r in E8 if "score" in r["fm"].get(fname, {})]
        d8 = {}
        for r in rows:
            d8.setdefault(r["dataset"], []).append(rel(r["fm"][fname]["score"], r["nf_chosen"], r["gib"]))
        register(f"H8-{fname}", f"{fname} beats NeuroForge's chosen ensemble (small data, holdout)", [np.mean(v) for v in d8.values()], min_effect=0.001)
""")

md(r"""
## E9 — Which PINN training fixes actually help?

Problems: the 1-D heat equation and viscous Burgers (shock). Baseline: random resampling, adaptive loss weights,
FP32, Adam only. Each fix changes one thing. Effect: relative reduction of the relative-L2 error vs the exact or
reference solution, paired by problem and seed.

* **H9a** residual-adaptive refinement (RAR) beats random resampling.
* **H9b** an L-BFGS polish after Adam helps.
* **H9c** FP64 helps.
* **H9d** causal training helps (literature is mixed: PINNBench found it helps with operator pre-training but hurts
  without — so CONTRADICTED is a plausible, useful outcome).
* **H9e** adaptive loss weights help (turning them off hurts).

| Verdict | Decision |
|---|---|
| SUPPORTED | Make that fix a **default** in `neuroforge pinn` and the Assistant's PINN solver. |
| CONTRADICTED | Keep it off by default and say so in the advisor (with this evidence). |
| NO PRACTICAL DIFFERENCE / INCONCLUSIVE | Keep it as an advisor suggestion only, off by default. |
""")

code(r"""
if "E9" in EXPERIMENTS:
    import torch
    from neuroforge.sciml.pinn import train_pinn
    steps = PRESET["pinn_steps"]
    CONFIGS = {
        "baseline": {}, "rar": {"resample": "rar"}, "lbfgs": {"lbfgs_steps": max(50, steps // 8)},
        "fp64": {"_fp64": True}, "causal": {"causal_eps": 5.0}, "no_adaptive": {"adaptive_weights": False},
    }
    problems = ["heat_1d"] if MODE == "smoke" else ["heat_1d", "burgers_1d"]
    for prob in problems:
        for seed in PRESET["pinn_seeds"]:
            for cname, cfg in CONFIGS.items():
                key = f"E9|{prob}|{seed}|{cname}"
                if STORE.done(key) or hours() > MAX_HOURS:
                    continue
                kw = {k: v for k, v in cfg.items() if not k.startswith("_")}
                old = torch.get_default_dtype()
                try:
                    if cfg.get("_fp64"):
                        torch.set_default_dtype(torch.float64)
                    res = train_pinn(prob, steps=steps if prob == "heat_1d" else int(steps * 1.5), seed=seed, log_every=10**9, **kw)
                    err = res.metrics["relative_l2_error"]
                    STORE.add({"key": key, "exp": "E9", "problem": prob, "seed": seed, "config": cname, "rel_l2": err, "seconds": res.seconds})
                    print(f"{prob:11s} seed {seed} {cname:12s} rel L2 {err:.4f}  ({res.seconds:.0f}s)")
                except Exception as exc:
                    STORE.add({"key": key, "exp": "E9", "problem": prob, "seed": seed, "config": cname, "error": str(exc)[:300]}); print("✗", key, exc)
                finally:
                    torch.set_default_dtype(old)
    E9 = pd.DataFrame([r for r in STORE.get("E9") if "error" not in r])
    if len(E9):
        piv = E9.pivot_table(index=["problem", "seed"], columns="config", values="rel_l2")
        def gain(fix, worse_is_fix=False):
            if fix not in piv or "baseline" not in piv:
                return []
            a, b = piv[fix], piv["baseline"]
            return list(((a - b) / b).dropna()) if worse_is_fix else list(((b - a) / b).dropna())
        for h, fix, title in [("H9a", "rar", "RAR beats random resampling"), ("H9b", "lbfgs", "L-BFGS polish helps"),
                              ("H9c", "fp64", "FP64 helps"), ("H9d", "causal", "Causal training helps")]:
            register(h, title, gain(fix), min_effect=0.02, min_n=2)
        register("H9e", "Adaptive loss weights help", gain("no_adaptive", worse_is_fix=True), min_effect=0.02, min_n=2)
        print(piv.round(4))
""")

md(r"""
## E10 — Can users trust the CV leaderboard order?

**Hypothesis H10.** Within a dataset, the order of models by cross-validated score matches their order on the
holdout: median Spearman ρ ≥ 0.6 across datasets.

| Verdict | Decision |
|---|---|
| SUPPORTED | Present the CV leaderboard as the ranking users can act on. |
| NOT SUPPORTED | Add repeated CV (e.g. 3×5-fold) and show rank uncertainty (overlapping intervals) in the leaderboard. |
""")

code(r"""
if "E10" in EXPERIMENTS and len(P):
    r10 = per_dataset(P, lambda r: r["spearman_cv_holdout"])
    med = float(np.median(list(r10.values()))) if r10 else float("nan")
    register_rate("H10", "CV ranking matches holdout ranking (median ρ ≥ 0.6)", int(med >= 0.6) if med == med else 0, 1 if med == med else 0, 1.0, n_datasets=len(r10),
                  note=f"median Spearman ρ = {med:.3f} over {len(r10)} datasets")
""")

md(r"""
## Results: verdicts, decisions and the report

The cell below applies the pre-registered verdict rules, writes `REPORT.md`, `verdicts.json`, figures and the raw
`results.jsonl`, and zips everything into **`neuroforge_research_results.zip`** — the one file to bring back.
""")

code(r"""
DECISIONS = {
    "H1": {"SUPPORTED": "Keep ensembling on by default.", "CONTRADICTED": "Default to the best single model; ensembles behind an option.",
           "NO PRACTICAL DIFFERENCE": "Default to the best single model; offer ensembles for competitions.", "INCONCLUSIVE": "Keep current behaviour; rerun in full mode."},
    "H1b": {"SUPPORTED": "Prefer stacking when it wins the honest score (already the rule); highlight it.", "CONTRADICTED": "Drop stacking from the default rules (saves time).",
            "NO PRACTICAL DIFFERENCE": "Keep both; prefer Caruana (interpretable weights).", "INCONCLUSIVE": "Keep both."},
    "H2": {"SUPPORTED": "Keep honest (cross-fitted) scores as the headline.", "CONTRADICTED": "Drop cross-fitting; report OOF with a bias note.",
           "NO PRACTICAL DIFFERENCE": "Drop cross-fitting to save time.", "INCONCLUSIVE": "Keep honest scores (conservative)."},
    "H3": {"SUPPORTED": "Trees stay the default tabular model and baseline.", "CONTRADICTED": "Promote the compiled MLP to default.",
           "NO PRACTICAL DIFFERENCE": "Trees default; MLP always in ensembles.", "INCONCLUSIVE": "Trees default; rerun."},
    "H4": {"SUPPORTED": "Turn tuning on by default with the measured trial count.", "CONTRADICTED": "Keep tuning off; spend budget on model diversity.",
           "NO PRACTICAL DIFFERENCE": "Keep tuning off by default.", "INCONCLUSIVE": "Keep tuning opt-in; rerun with more trials."},
    "H5": {"SUPPORTED": "Show conformal uncertainty by default everywhere.", "NOT SUPPORTED": "Label as approximate; add per-class (Mondrian) conformal.", "INCONCLUSIVE": "Keep; rerun."},
    "H6a": {"SUPPORTED": "Promote the label-issue detector to a review table.", "NOT SUPPORTED": "Soft warning only; improve thresholds.", "INCONCLUSIVE": "Keep soft warning."},
    "H6b": {"SUPPORTED": "Offer 'clean and retrain' as a next step.", "CONTRADICTED": "Never auto-remove rows; flag only.", "NO PRACTICAL DIFFERENCE": "Flag only.", "INCONCLUSIVE": "Flag only."},
    "H7a": {"SUPPORTED": "Shift check is reliable: surface it in the plan card.", "NOT SUPPORTED": "Rework the detector before surfacing it.", "INCONCLUSIVE": "Keep as soft warning."},
    "H7b": {"SUPPORTED": "Warn that CV is optimistic under shift (evidence-backed).", "CONTRADICTED": "Investigate: shift did not hurt here.", "NO PRACTICAL DIFFERENCE": "Soften the shift wording.", "INCONCLUSIVE": "Keep wording."},
    "H7c": {"SUPPORTED": "Use adversarial AUC to size the expected CV error.", "NOT SUPPORTED": "Do not claim it predicts error size.", "INCONCLUSIVE": "Do not claim it yet."},
    "H8-tabpfn": {"SUPPORTED": "Integrate TabPFN as opt-in zoo member with license prompt.", "CONTRADICTED": "Do not integrate now.",
                  "NO PRACTICAL DIFFERENCE": "Ensemble member only.", "INCONCLUSIVE": "Rerun on GPU; check licence."},
    "H8-tabicl": {"SUPPORTED": "Integrate TabICL as a zoo member.", "CONTRADICTED": "Do not integrate now.", "NO PRACTICAL DIFFERENCE": "Ensemble member only.", "INCONCLUSIVE": "Rerun on GPU."},
    "H9a": {"SUPPORTED": "Make RAR the PINN default.", "CONTRADICTED": "Keep random resampling.", "NO PRACTICAL DIFFERENCE": "Advisor tip only.", "INCONCLUSIVE": "Advisor tip only."},
    "H9b": {"SUPPORTED": "Add an L-BFGS polish by default.", "CONTRADICTED": "Keep Adam only.", "NO PRACTICAL DIFFERENCE": "Advisor tip only.", "INCONCLUSIVE": "Advisor tip only."},
    "H9c": {"SUPPORTED": "Offer FP64 by default on CPU/GPU that supports it.", "CONTRADICTED": "Keep FP32.", "NO PRACTICAL DIFFERENCE": "Keep FP32 (faster).", "INCONCLUSIVE": "Keep FP32."},
    "H9d": {"SUPPORTED": "Turn causal training on for time-dependent PDEs.", "CONTRADICTED": "Keep causal off; tell users why (evidence).", "NO PRACTICAL DIFFERENCE": "Advisor tip only.", "INCONCLUSIVE": "Advisor tip only."},
    "H9e": {"SUPPORTED": "Keep adaptive loss weights on (current default).", "CONTRADICTED": "Turn adaptive weights off by default.", "NO PRACTICAL DIFFERENCE": "Keep on (harmless).", "INCONCLUSIVE": "Keep on."},
    "H10": {"SUPPORTED": "Present the CV leaderboard as actionable.", "NOT SUPPORTED": "Add repeated CV and rank intervals.", "INCONCLUSIVE": "Add rank intervals."},
}

V = verdicts()
rows = []
for k, h in V.items():
    if h["kind"] == "comparison":
        ev = f"{h['wins']}–{h['losses']} (ties {h['ties']}), median {100*h['median']:+.2f}% [{100*h['ci'][0]:+.2f}, {100*h['ci'][1]:+.2f}], p_holm {h['p_holm'] if h.get('p_holm') is None else round(h['p_holm'], 4)}"
    else:
        ev = (f"{h['successes']}/{h['n']} ({h['share']:.0%} vs needed {h['needed']:.0%}; {h['n_datasets']} datasets)" if h["n"] else "not run")
    rows.append({"id": k, "hypothesis": h["title"], "n": h["n"], "evidence": ev, "verdict": h["verdict"],
                 "decision": DECISIONS.get(k, {}).get(h["verdict"], "—"), "note": h.get("note", "")})
VERD = pd.DataFrame(rows)
print(VERD[["id", "verdict", "evidence"]].to_string(index=False))
(OUT / "verdicts.json").write_text(json.dumps(rows, indent=2, default=str))

# figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
figs = []
if len(P):
    fig, ax = plt.subplots(figsize=(7, 4))
    g = per_dataset(P, lambda r: 100 * rel(r["chosen_holdout"], r["holdout"][r["best_cv"]], r["gib"]))
    s = pd.Series(g).sort_values(); ax.barh(s.index, s.values, color=["#c0392b" if v < 0 else "#2f6fde" for v in s.values])
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("holdout gain of chosen rule vs best single model (%)"); ax.set_title("E1  Ensembles vs best single model")
    fig.tight_layout(); fig.savefig(OUT / "E1_ensemble_gain.png", dpi=150); figs.append("E1_ensemble_gain.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    c = pd.Series(per_dataset(P, lambda r: r["coverage"])).sort_values(); ax.barh(c.index, c.values, color="#2f6fde")
    ax.axvspan(0.87, 0.93, color="#4cc38a", alpha=0.25, label="pre-registered band"); ax.axvline(0.9, color="k", lw=0.8)
    ax.set_xlim(0.7, 1.0); ax.set_xlabel("holdout coverage (target 0.90)"); ax.set_title("E5  Conformal coverage"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "E5_coverage.png", dpi=150); figs.append("E5_coverage.png"); plt.close(fig)
E9r = [r for r in STORE.get("E9") if "error" not in r]
if E9r:
    d = pd.DataFrame(E9r).groupby(["problem", "config"])["rel_l2"].median().unstack(0)
    ax = d.plot.bar(figsize=(7, 4), logy=True, color=["#2f6fde", "#f0b429"][: d.shape[1]])
    ax.set_ylabel("relative L2 error (median over seeds)"); ax.set_title("E9  PINN training fixes"); plt.xticks(rotation=0)
    plt.tight_layout(); plt.savefig(OUT / "E9_pinn.png", dpi=150); figs.append("E9_pinn.png"); plt.close()

# report
L = ["# NeuroForge v3 research results", "", f"Mode **{MODE}** · data source **{DATA_SOURCE}** · {len(DATASETS)} datasets · "
     f"runtime {hours():.2f} h · NeuroForge {neuroforge.__version__}", "",
     "Verdicts follow the pre-registered rules in the notebook (sign test across datasets, Holm-corrected, "
     f"α = {ALPHA}; equivalence margin ±{100*EQUIVALENCE:.1f}%). Every score is on a holdout split no model or rule saw.", ""]
if DEVIATIONS:
    L += ["**Deviations from the plan:** " + "; ".join(DEVIATIONS), ""]
L += ["| ID | Hypothesis | Evidence | Verdict | Decision |", "|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['id']} | {r['hypothesis']} | {r['evidence']} | **{r['verdict']}** | {r['decision']} |")
L += ["", "## Notes"] + [f"- {r['id']}: {r['note']}" for r in rows if r["note"]]
if FAILED:
    L += ["", "## Datasets that failed to load"] + [f"- {f['name']} ({f['id']}): {f['error']}" for f in FAILED]
L += ["", "## Figures"] + [f"![{f}]({f})" for f in figs]
L += ["", "## Environment", "```json", json.dumps(ENV, indent=2), "```"]
(OUT / "REPORT.md").write_text("\n".join(L))
if len(P):
    P.drop(columns=["key"]).to_csv(OUT / "protocol_runs.csv", index=False)

zpath = OUT.parent / "neuroforge_research_results.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for f in OUT.iterdir():
        z.write(f, f"nf_research/{f.name}")
print(f"\nDone in {hours():.2f} h. Bring back: {zpath.resolve()}")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
}
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
