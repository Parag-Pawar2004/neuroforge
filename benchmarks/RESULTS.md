# Benchmarks

Baseline = scikit-learn HistGradientBoosting. NeuroForge = guided mode (recommended graph, LR finder, early stopping). Test-set score, mean ± std over seeds [0, 1, 2]; CPU only (2.15.0+cu132).

| dataset | task | rows | metric | baseline | NeuroForge | Δ (NF − baseline) | NF time/run |
|---|---|---|---|---|---|---|---|
| breast_cancer | binary | 569 | accuracy | 0.953 ± 0.019 | 0.965 ± 0.009 | +0.012 | 3.8s |
| wine | multiclass | 178 | accuracy | 0.988 ± 0.017 | 0.975 ± 0.017 | -0.012 | 1.9s |
| digits (tabular) | multiclass | 1797 | accuracy | 0.963 ± 0.006 | 0.960 ± 0.010 | -0.002 | 5.4s |
| diabetes | regression | 442 | r2 | 0.094 ± 0.183 | 0.233 ± 0.140 | +0.139 | 1.4s |
| digits (8x8 images, CNN) | multiclass | 1797 | accuracy | 0.967 ± 0.002 | 0.989 ± 0.006 | +0.022 | 5.0s |

Small tabular datasets are where gradient boosting is expected to be hard to beat; where it wins, NeuroForge says so in the app.
