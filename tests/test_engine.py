import math

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, make_regression
from sklearn.preprocessing import StandardScaler

from neuroforge.compiler import compile_graph
from neuroforge.engine.advisor import advise, traffic_light
from neuroforge.engine.baselines import train_baseline
from neuroforge.engine.hpo import run_hpo
from neuroforge.engine.lr_finder import find_lr
from neuroforge.engine.trainer import TrainConfig, TrainData, Trainer
from neuroforge.ir.schema import TuneSpec
from neuroforge.recommender import mlp_graph


def cancer(seed=0):
    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X).astype("float32")
    idx = np.random.default_rng(seed).permutation(len(y))
    X, y = X[idx], y[idx]
    t = torch.from_numpy
    return (
        X,
        y,
        TrainData((t(X[:400]),), t(y[:400].astype("int64")), (t(X[400:]),), t(y[400:].astype("int64"))),
    )


def module(n=30, out=1, hidden=(32, 16), **kw):
    return compile_graph(mlp_graph(n, out, list(hidden), **kw)).build_module()


def test_learning_sanity_overfit_one_batch():
    """Catches broken wiring: every template must be able to memorize 64 samples."""
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.normal(size=(64, 10)).astype("float32"))
    y = torch.from_numpy(rng.integers(0, 3, 64))
    for kw in ({}, {"residual": True}, {"norm": "LayerNorm"}):
        m = module(10, 3, (64, 64, 64), dropout=0.0, **kw)
        cfg = TrainConfig(
            task="multiclass",
            epochs=150,
            lr=5e-3,
            batch_size=64,
            patience=1000,
            weight_decay=0,
            scheduler="none",
            class_weights=False,
        )
        r = Trainer(m, cfg).fit(TrainData((x,), y, (x,), y))
        assert min(h["train_loss"] for h in r.history) < 0.05, kw


def test_known_accuracy_on_breast_cancer():
    _, _, data = cancer()
    r = Trainer(module(), TrainConfig(task="binary", epochs=60, lr=3e-3, seed=0)).fit(data)
    assert max(h["val_metric"] for h in r.history) > 0.93


def test_reproducible_with_seed():
    _, _, data = cancer()
    cfg = TrainConfig(task="binary", epochs=5, lr=3e-3, seed=7)
    a = Trainer(module(), cfg).fit(data).history
    b = Trainer(module(), cfg).fit(data).history
    assert [h["train_loss"] for h in a] == [h["train_loss"] for h in b]


def test_telemetry_reports_healthy_update_ratio_and_activation_stats():
    _, _, data = cancer()
    r = Trainer(module(), TrainConfig(task="binary", epochs=8, lr=1e-3, telemetry_every=2)).fit(data)
    tel = r.history[-1]["telemetry"]
    assert {"fc1", "fc2", "out"} <= set(tel)
    ratios = [tel[k]["update_ratio"] for k in ("fc1", "fc2", "out")]
    assert all(1e-5 < v < 0.1 for v in ratios), ratios
    assert all("grad_norm" in tel[k] for k in ("fc1", "out"))
    assert "dead_frac" in tel["act1"] or "dead_frac" in tel.get("act2", {})


def test_early_stopping_restores_best_and_scheduler_variants():
    _, _, data = cancer()
    for sched in ("cosine", "onecycle", "plateau", "none"):
        r = Trainer(module(), TrainConfig(task="binary", epochs=6, scheduler=sched, lr=1e-3)).fit(data)
        assert len(r.history) >= 1 and not r.diverged
    r = Trainer(module(), TrainConfig(task="binary", epochs=200, lr=1e-2, patience=3)).fit(data)
    assert "early_stopping" in r.stopped_reason and len(r.history) < 200


def test_grad_accumulation_and_optimizers():
    _, _, data = cancer()
    for opt in ("adamw", "sgd", "rmsprop"):
        r = Trainer(
            module(), TrainConfig(task="binary", epochs=3, optimizer=opt, accum_steps=2, lr=1e-3)
        ).fit(data)
        assert math.isfinite(r.history[-1]["train_loss"])


def test_regression_task_and_baseline():
    X, y = make_regression(400, 8, noise=5, random_state=0)
    X = StandardScaler().fit_transform(X).astype("float32")
    y = ((y - y.mean()) / y.std()).astype("float32")
    t = torch.from_numpy
    data = TrainData((t(X[:300]),), t(y[:300]), (t(X[300:]),), t(y[300:]))
    r = Trainer(module(8, 1), TrainConfig(task="regression", epochs=60, lr=3e-3)).fit(data)
    assert r.history[-1]["val_metric"] > 0.9
    b = train_baseline(X[:300], y[:300], X[300:], y[300:], "regression")
    assert b.metrics["r2"] > 0.5


def test_divergence_is_detected_and_advised():
    _, _, data = cancer()
    data.x_train[0][0, 0] = float("nan")
    r = Trainer(module(), TrainConfig(task="binary", epochs=5, batch_size=400, lr=1e-3)).fit(data)
    assert r.diverged
    adv = advise(r.history)
    assert adv[0].code == "NF0403" and traffic_light(r.history, adv)["light"] == "red"


def test_checkpoint_resume_matches_uninterrupted_run(tmp_path):
    _, _, data = cancer()
    base = TrainConfig(task="binary", epochs=6, lr=3e-3, seed=1, patience=100)
    full = Trainer(module(), base).fit(data).history
    cfg = TrainConfig(**{**base.to_dict(), "checkpoint_dir": str(tmp_path)})
    seen = []
    Trainer(module(), cfg, on_epoch=seen.append, should_stop=lambda: len(seen) >= 3).fit(
        data
    )  # "crash" after 3 epochs
    cfg2 = TrainConfig(**{**base.to_dict(), "checkpoint_dir": str(tmp_path), "resume": True})
    resumed = Trainer(module(), cfg2).fit(data).history
    assert len(resumed) == 6
    assert np.allclose([h["train_loss"] for h in full], [h["train_loss"] for h in resumed], atol=1e-5)


def test_cancel_via_should_stop():
    _, _, data = cancer()
    n = []
    r = Trainer(
        module(),
        TrainConfig(task="binary", epochs=50),
        on_epoch=lambda rec: n.append(rec),
        should_stop=lambda: len(n) >= 2,
    ).fit(data)
    assert r.stopped_reason == "cancelled" and len(r.history) == 2


def test_lr_finder_suggests_sane_lr_and_restores_model():
    _, _, data = cancer()
    m = module()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    res = find_lr(m, data.x_train, data.y_train, TrainConfig(task="binary"))
    assert 1e-4 <= res.suggested <= 1e-2 and len(res.lrs) > 10
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())


def test_advisor_rules_on_synthetic_histories():
    def rec(e, tl, vl, tel=None):
        return {"epoch": e, "train_loss": tl, "val_loss": vl, "telemetry": tel or {}}

    overfit = [rec(i, 1 - 0.1 * i, 0.5 + (0.05 * (i - 3) if i > 3 else -0.05 * i)) for i in range(10)]
    assert "NF0404" in {a.code for a in advise(overfit)}
    stuck = [rec(i, 0.693, 0.693) for i in range(10)]
    a = advise(stuck)
    assert "NF0405" in {x.code for x in a} and traffic_light(stuck, a)["label"] == "stuck"
    vanish = [
        rec(
            i,
            1 - 0.05 * i,
            1 - 0.04 * i,
            {"l1": {"update_ratio": 1e-7}, "l2": {"update_ratio": 1e-4}, "l3": {"update_ratio": 2e-3}},
        )
        for i in range(5)
    ]
    v = [x for x in advise(vanish) if x.code == "NF0401"]
    assert v and v[0].nodes == ["l1"]
    dead = [rec(i, 1 - 0.05 * i, 1 - 0.04 * i, {"act1": {"dead_frac": 0.8}}) for i in range(4)]
    assert "NF0402" in {x.code for x in advise(dead)}
    hot = [
        rec(i, 1 - 0.05 * i, 1 - 0.04 * i, {"a": {"update_ratio": 0.2}, "b": {"update_ratio": 0.3}})
        for i in range(4)
    ]
    assert "NF0406" in {x.code for x in advise(hot)}
    healthy = [rec(i, 1 / (i + 1), 1 / (i + 1.2), {"a": {"update_ratio": 1e-3}}) for i in range(8)]
    assert traffic_light(healthy, advise(healthy))["light"] == "green"


def test_hpo_over_marked_tunables():
    _, _, data = cancer()
    g = mlp_graph(30, 1, [16], dropout=0.3)
    for n in g.nodes:
        if n.op == "Dropout":
            n.tune = {"p": TuneSpec(low=0.0, high=0.5)}
    res = run_hpo(g, data, TrainConfig(task="binary", epochs=6), n_trials=6, tune_lr=True)
    assert "lr" in res.best_params and any(k.endswith(".p") for k in res.best_params)
    assert len(res.trials) == 6 and compile_graph(res.best_graph).ok
