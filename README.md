# Budget-Constrained Bank Churn Prediction

DS675 Machine Learning, Mini-Project Milestone 4 (Fall 2026).
Group: _Member A_, _Member B_, _Member C_.

We study which training objectives and model-selection criteria find the most
churners when a bank can contact only 5%, 10% or 20% of its customers.

- Dataset: [Bank Customer Churn (Kaggle)](https://www.kaggle.com/datasets/abbas829/bank-customer-churn)
- Milestone 2 proposal: _link_
- Report: _link_ · Video: _link_

## Repository layout

| Path | Contents |
| --- | --- |
| `data/` | `Bank_Churn.csv` (see Setup) and `test_ids.csv`, the frozen test split |
| `src/config.py` | Seed, paths, column roles and evaluation settings |
| `src/harness.py` | Shared split, folds, preprocessing, metrics and OOF runner |
| `notebooks/` | One notebook per stage, run in numeric order |
| `results/oof/` | Out-of-fold predictions, one CSV per model variant |
| `results/test/` | Final held-out test predictions (written once, in Phase 6) |
| `results/params/` | Tuned hyperparameters as JSON |
| `figures/` | Figures used in the report |

| Notebook | Owner | Produces |
| --- | --- | --- |
| `00_eda.ipynb` | A | Data checks and EDA figures |
| `01_kaggle_repro.ipynb` | A | Kaggle baseline reproduction table |
| `02_rq1_objectives.ipynb` | B | RQ1 tables and gains chart |
| `03_rq2_selection.ipynb` | A | RQ2 tables |
| `04_rq3_calibration.ipynb` | C | RQ3 reliability diagrams and threshold tables |
| `05_final_test.ipynb` | A | Final test-set tables with confidence intervals |

## Setup

### Option 1: Google Colab (default, nothing to install)

1. In Colab: **File → Open notebook → GitHub**, search `purnaeshprabu/bank-churn-budget`, and open your notebook.
2. Run the first cell. It clones the repo (or pulls the latest version), makes `src/` importable,
   and asks you to upload `Bank_Churn.csv` if the file is not in the repo.
3. Save your work with **File → Save a copy in GitHub** → this repo, branch `main`,
   the same path (e.g. `notebooks/02_rq1_objectives.ipynb`), with a short commit message.
4. Small output files (e.g. tuned parameters as JSON) go up with **Add file → Upload files**
   on the GitHub page, into the matching `results/` folder.

### Option 2: Local Python (for anyone comfortable with it)

```bash
git clone https://github.com/purnaeshprabu/bank-churn-budget.git
cd bank-churn-budget
python3 -m venv .venv              # Python 3.11 or newer
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dataset is already in `data/`. Open the notebooks in VS Code or Jupyter. Use `git pull` before you start and `git push` when you finish.

## Harness API (`src/harness.py`)

Start every RQ notebook with the setup cell, then `from src.harness import *`.

| Need | Call |
| --- | --- |
| Training rows (8,000) | `X, y = get_train()` |
| Test rows (2,000, locked) | `get_test(confirm="FINAL")`, only in `05_final_test.ipynb` |
| Model with preprocessing | `make_pipeline(model, scale=True)` (`scale=False` for tree models) |
| Compare a model on the shared 5×3 folds | `res = run_oof(pipe, X, y, "family__variant")` → saves `results/oof/<name>.csv` |
| Mean ± SD table of several runs | `compare_table([res1, res2, ...])` |
| Fold-by-fold comparison of two runs | `paired_difference(res_a, res_b, "prec@10")` |
| Folds for hyperparameter searches | `cv=get_tuning_cv()` |
| Search scoring | `"roc_auc"`, `"average_precision"`, `p_at_10_scorer`, or all three: `SCORERS` |
| Ranking objectives (LGBMRanker) | `run_oof(..., fit_params_fn=ranking_groups(500))` |
| Fixed-budget metrics | `precision_at_k`, `recall_at_k`, `lift_at_k`, `budget_metrics` (k = 0.05, 0.10, 0.20) |
| Threshold metrics | `threshold_metrics(y, p, t)`, `best_f1_threshold`, `threshold_for_rate` |
| Random-selection baseline | `random_baseline(y, n_customers=1600)` (one fold) or `2000` (test) |
| Confidence interval | `bootstrap_ci(y, p, metric)` |
| Save / load tuned settings | `save_params(name, params)`, `load_params(name)` |
| Report figures | `set_plot_style()`, `plot_gains({...})`, colours in `PALETTE` |

Saved OOF files have columns `row_id, repeat, fold, y, p`. Ties in top-k selection are broken by
row order, so every metric is deterministic.

## Rules

- **One owner per notebook** (see the table above). Only the owner saves it, so nobody overwrites anyone.
- `src/` is edited only by Member A; everyone else gets updates by rerunning the first cell.
- Never load the test rows outside `05_final_test.ipynb`.
- All preprocessing is fitted inside CV folds via `src/harness.py`.

## Attribution

`src/kaggle_baseline.py` and `01_kaggle_repro.ipynb` reimplement the feature engineering,
robust scaler, encoding and tuned hyperparameters of
[Simge Erek's notebook](https://www.kaggle.com/code/simgeerek/churn-prediction-using-machine-learning).
The Kaggle baseline used in every comparison is her tuned LightGBM, re-evaluated leakage-free:
`run_oof(make_simge_pipeline("lgbm"), X, y, "kaggle__simge_lgbm")`.

## Data license

`data/Bank_Churn.csv` is the [Bank Customer Churn dataset](https://www.kaggle.com/datasets/abbas829/bank-customer-churn)
by abbas829 on Kaggle, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
It is included unmodified (SHA-256 `b92dc6ce334347fdb64ce17c8637dab0053bd368d1e823335bbaf1f21ed34725`).
All cleaning and preprocessing happens in code (`src/`, `notebooks/`).
