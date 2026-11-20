import numpy as np
import pandas as pd
import polars as pl

from neuroforge.data.leakage import detect_target_leaks, duplicate_overlap
from neuroforge.data.pipeline import TabularPreprocessor
from neuroforge.data.profile import detect_task, profile_dataset
from neuroforge.data.roles import detect_roles
from neuroforge.data.splits import make_split


def make_df(n=600, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n)
    plan = rng.choice(["basic", "plus", "pro"], n)
    y = (age + rng.normal(0, 10, n) > 55).astype(int)
    return pl.DataFrame(
        {
            "customer_id": [f"c{i}" for i in range(n)],
            "age": age,
            "plan": plan,
            "constant": [1] * n,
            "signup": pd.date_range("2020-01-01", periods=n, freq="D"),
            "churned": y,
        }
    )


def test_profile_and_task_detection():
    df = make_df()
    p = profile_dataset(df, "churned")
    assert p.task == "binary" and abs(sum(p.class_balance.values()) - 1) < 1e-6
    assert p.n_rows == 600 and p.column("plan").kind == "categorical"
    assert detect_task(pl.Series(np.random.default_rng(0).normal(size=200))) == "regression"
    assert detect_task(pl.Series(["a", "b", "c"] * 50)) == "multiclass"


def test_roles_detect_id_constant_date_and_overrides():
    df = make_df()
    p = profile_dataset(df, "churned")
    roles = detect_roles(p)
    assert roles["customer_id"].role == "id" and "excluding" in roles["customer_id"].reason
    assert roles["constant"].role == "constant"
    assert roles["signup"].role == "date"
    assert roles["age"].role == "numeric" and roles["plan"].role == "categorical"
    assert detect_roles(p, {"customer_id": "categorical"})["customer_id"].role == "categorical"


def test_splits_reproducible_stratified_and_time():
    y = np.array([0] * 90 + [1] * 10)
    a, b = make_split(100, y, seed=3), make_split(100, y, seed=3)
    assert (a.train == b.train).all() and a.method == "stratified"
    assert (
        set(a.train).isdisjoint(a.test)
        and set(a.val).isdisjoint(a.test)
        and len(a.train) + len(a.val) + len(a.test) == 100
    )
    assert y[a.test].sum() >= 1
    t = make_split(100, y, time_order=np.arange(100))
    assert t.method == "time" and t.train.max() < t.val.min() < t.test.min()


def test_preprocessor_fit_on_train_only_and_roundtrip(tmp_path):
    df = make_df().to_pandas() if False else pd.DataFrame(make_df().to_dict(as_series=False))
    tr, te = df.iloc[:400], df.iloc[400:].copy()
    te.loc[te.index[0], "age"] = 10_000  # extreme test value must not change train statistics
    prep = TabularPreprocessor(["age"], ["plan"], [], "churned", "binary").fit(tr)
    mean_before = prep.ct.named_transformers_["num"].named_steps["sc"].mean_.copy()
    x = prep.transform(te)
    assert (prep.ct.named_transformers_["num"].named_steps["sc"].mean_ == mean_before).all()
    assert x.shape[1] == prep.n_features == 1 + 3 and x.dtype == np.float32
    unseen = te.copy()
    unseen["plan"] = "never_seen"
    assert prep.transform(unseen).shape == x.shape  # unseen categories handled
    y = prep.fit_target(tr["churned"])
    assert set(np.unique(y)) <= {0, 1}
    prep.save(tmp_path)
    assert (tmp_path / "preprocessor.joblib").exists() and (tmp_path / "schema.json").exists()


def test_leak_detector_flags_target_copies_but_not_ids():
    rng = np.random.default_rng(0)
    n = 800
    y = rng.integers(0, 2, n)
    X = pd.DataFrame(
        {
            "noise": rng.normal(size=n),
            "refund_issued": np.where(y == 1, rng.normal(5, 0.1, n), rng.normal(0, 0.1, n)),
            "row_id": np.arange(n),
        }
    )
    tr, va = slice(0, 560), slice(560, n)
    found = detect_target_leaks(X.iloc[tr], y[tr], X.iloc[va], y[va], "binary")
    names = [f.column for f in found]
    assert names == ["refund_issued"], names
    assert "suspiciously good" in found[0].message


def test_leak_detector_regression_and_duplicates():
    rng = np.random.default_rng(1)
    x = rng.normal(size=600)
    X = pd.DataFrame({"a": x, "b": rng.normal(size=600)})
    y = 3 * x + 0.01 * rng.normal(size=600)
    assert [f.column for f in detect_target_leaks(X[:400], y[:400], X[400:], y[400:], "regression")] == ["a"]
    tr = pd.DataFrame({"a": [1, 2, 3], "b": [1, 1, 1]})
    te = pd.DataFrame({"a": [3, 9], "b": [1, 1]})
    assert duplicate_overlap(tr, te) == 1


def test_leak_detector_uses_one_category_mapping_for_train_and_val():
    rng = np.random.default_rng(2)
    names = np.array(["gold", "silver", "bronze"])
    y_tr = np.r_[0, 1, 2, rng.integers(0, 3, 597)]  # train meets gold, silver, bronze in that order
    y_va = np.r_[2, 1, 0, rng.integers(0, 3, 297)]  # validation meets them in reverse order
    X_tr = pd.DataFrame({"tier": names[y_tr], "noise": rng.normal(size=600)})
    X_va = pd.DataFrame({"tier": names[y_va], "noise": rng.normal(size=300)})
    found = detect_target_leaks(X_tr, y_tr, X_va, y_va, "multiclass")
    assert [f.column for f in found] == ["tier"]
