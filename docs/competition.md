# Competition mode

Competition mode is NeuroForge's Kaggle workflow. Give it a training table (and, if you have them, the test table and
the sample submission) and it returns an audited, cross-validated, ensembled model, a `submission.csv` in the exact
format the competition expects, and a model card that explains every number.

```bash
neuroforge compete data/                       # a folder with train.csv, test.csv, sample_submission.csv
neuroforge compete train.csv --target y --metric auc --tune 30
neuroforge compete --kaggle playground-series-s5e1 --fast     # downloads with the official Kaggle CLI
neuroforge compete train.csv --target y --practice 0.2        # no test file: hide 20% as a practice leaderboard
```

In the Assistant: attach `train.csv`, `test.csv` and `sample_submission.csv` and say *"make a Kaggle submission with
AUC"*, or try *"run competition mode on the churn sample"*. `/compete auc 10 folds` works too.

```python
from neuroforge.compete import run_competition
res = run_competition("train.csv", "target", test="test.csv", sample_submission="sample_submission.csv",
                      metric="roc_auc", tune_trials=30, out_dir="runs/compete")
print(res.summary())          # honest CV score, chosen combination, best single model
res.submission.head()         # pandas DataFrame, also written to runs/compete/submission.csv
```

## What it does

| Step | Details |
|---|---|
| Plan | Detects the task, picks the metric (default: ROC AUC for binary, log loss for multiclass, RMSE for regression), the id column and the CV scheme; excludes id/constant columns; adds stateless date parts and text-length features. |
| Audit | Single-column leak detector, duplicate rows and train/test overlap, class balance, **adversarial validation** (can a model tell train from test? which columns differ most?), and after training **label-issue detection** from out-of-fold probabilities. |
| Cross-validation | `auto`, `kfold`, `stratified`, `group` (no group on both sides) or `time` (forward chaining). Preprocessing is fit inside each fold. |
| Model zoo | Histogram gradient boosting, LightGBM, XGBoost, CatBoost (when installed), extra trees, random forest, logistic/ridge, and a NeuroForge MLP built by the recommender and compiled from the IR. `--fast` runs the first three without LightGBM/XGBoost/CatBoost. |
| Tuning | Optuna TPE with median pruning across folds for gradient boosting (seeded random search if Optuna is missing). |
| Combination | Best single model vs Caruana ensemble selection vs level-2 stacking, chosen by an **honest** score: each rule is chosen on half of the out-of-fold rows and scored on the other half, then swapped. |
| Uncertainty | Split-conformal intervals (regression) or prediction sets (classification) from out-of-fold scores, with coverage checked on held-out rows; expected calibration error. |
| Explanation | Permutation importance of raw columns on the best single model's fold models. |
| Outputs | `submission.csv` (matches the sample's columns: probability, label, or one column per class), `oof_predictions.csv`, `MODEL_CARD.md`, `result.json`, `tuning_trials.json`. Binary label metrics get a tuned decision threshold. |

16 metrics: `roc_auc`, `log_loss`, `pr_auc`, `brier`, `accuracy`, `balanced_accuracy`, `f1`, `mcc`, `qwk`, `rmse`, `mse`,
`mae`, `r2`, `rmsle`, `mape`, `smape` (plus aliases such as `auc`, `logloss`, `kappa`).

## Honest numbers

Competition mode never reports a score that something has already been tuned on. The leaderboard shows
cross-validated means and spreads; the headline is the cross-fitted score of the chosen combination; the practice
leaderboard (`--practice`) scores the full pipeline on rows it never saw. It never claims a Kaggle leaderboard score,
and it never submits for you: it prints the `kaggle competitions submit` command.

## Browser version

The zero-install demo runs the same pipeline in JavaScript (`web/compete.js`): gradient boosting written for the
browser, a linear model and the NeuroForge MLP, honest best-single vs Caruana choice, conformal uncertainty, the audit
(leaks, duplicates, adversarial shift, label issues), permutation importance and `submission.csv`. LightGBM, XGBoost,
CatBoost, Optuna tuning and stacking need the Python app. `tests/test_compete.py` checks the browser metrics against
scikit-learn and runs the browser pipeline under Node.

## API

`POST /api/compete` `{dataset_id, target, test_id?, sample_id?, metric?, folds?, cv?, group_col?, time_col?, models?,
tune_trials?, time_budget?, fast?, practice?, plan_only?}` returns `{compete_id, plan}`; stream events on
`/ws/compete/{id}`; poll `GET /api/compete/{id}`; cancel with `POST /api/compete/{id}/cancel`; download files from
`GET /api/compete/{id}/files/{name}`; `GET /api/compete/options` lists metrics and models.

See also [ADR 8](adr/0008-honest-competition-mode.md) and the research notebook in [`research/`](../research/README.md).
