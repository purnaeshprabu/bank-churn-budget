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

```bash
git clone <repo-url>
cd bank-churn-budget
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `Bank_Churn.csv` from the Kaggle page above into `data/`.

## Rules

- Never load the test rows outside `05_final_test.ipynb`.
- All preprocessing is fitted inside CV folds via `src/harness.py`.
- One branch per member; merge to `main` after another member has looked at it.

## Attribution

Parts of `01_kaggle_repro.ipynb` adapt code from
[Simge Erek's notebook](https://www.kaggle.com/code/simgeerek/churn-prediction-using-machine-learning).
