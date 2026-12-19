# NeuroForge v3 research

`neuroforge_v3_experiments.ipynb` tests the research ideas in the v3 blueprint
([`docs/blueprint/NeuroForge-v3-Blueprint.pdf`](../docs/blueprint/NeuroForge-v3-Blueprint.pdf)) on public data.
It is **pre-registered**: hypotheses, metrics, thresholds and decision rules are fixed in the notebook, and every
verdict (SUPPORTED, CONTRADICTED, NO PRACTICAL DIFFERENCE, INCONCLUSIVE) already maps to a roadmap decision, so a
negative result is as useful as a positive one.

| Exp. | Question |
|---|---|
| E1 | Do honest ensembles beat the best single model on held-out data? Stacking vs Caruana? |
| E2 | Is the cross-fitted score a better forecast of held-out performance than in-sample OOF? |
| E3 | Do tree models beat the compiled NeuroForge MLP on tabular data (replication)? |
| E4 | Is Optuna tuning worth its cost? |
| E5 | Do conformal intervals/sets reach their promised coverage? |
| E6 | Does the label-issue detector find flipped labels, and does cleaning help? |
| E7 | Does the adversarial shift check flag shifted test sets and predict the CV error? |
| E8 | Do TabPFN / TabICL beat NeuroForge's ensemble on small data? |
| E9 | Which PINN training fixes (RAR, L-BFGS, FP64, causal training, adaptive weights) help? |
| E10 | Does the CV leaderboard order match the held-out order? |

## Run it

**Kaggle:** *New notebook → File → Import notebook*, Settings → Internet **on** (GPU optional), then
*Save Version → Save & Run All (Commit)*. Download `neuroforge_research_results.zip` from the version's Output tab.

**Colab:** upload, choose a T4 runtime, *Run all*; results are zipped at the end. A restarted run resumes.

Modes: `smoke` (≈5 minutes, bundled datasets), `standard` (≈4–7 hours, ~20 OpenML datasets, 2 seeds),
`full` (≈10–12 hours, more datasets and seeds).

`python research/build_notebook.py` regenerates the notebook from source.
