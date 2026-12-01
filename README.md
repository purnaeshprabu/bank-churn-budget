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
| `03_rq2_selection.ipynb` | C | RQ2 tables |
| `04_rq3_calibration.ipynb` | C | RQ3 tables, reliability diagrams, cost sensitivity |
| `05_final_test.ipynb` | A | Final test-set tables with confidence intervals |
| `06_demo.ipynb` | C | Budget-slider demo |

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

Download `Bank_Churn.csv` from the Kaggle page above into `data/`, then open the notebooks
in VS Code or Jupyter. Use `git pull` before you start and `git push` when you finish.

## Rules

- **One owner per notebook** (see the table above). Only the owner saves it, so nobody overwrites anyone.
- `src/` is edited only by Member A; everyone else gets updates by rerunning the first cell.
- Never load the test rows outside `05_final_test.ipynb`.
- All preprocessing is fitted inside CV folds via `src/harness.py`.

## Attribution

Parts of `01_kaggle_repro.ipynb` adapt code from
[Simge Erek's notebook](https://www.kaggle.com/code/simgeerek/churn-prediction-using-machine-learning).
