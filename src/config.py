"""Project-wide constants. Every notebook and module imports from here,
so the seed, paths and column roles are defined exactly once."""

from pathlib import Path

# --- Reproducibility -------------------------------------------------------
SEED = 473                      # used for the split, CV folds and every model

# --- Paths (resolved from the repo root, so notebooks work from any folder) -
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "Bank_Churn.csv"
TEST_IDS = ROOT / "data" / "test_ids.csv"
RESULTS = ROOT / "results"
OOF_DIR = RESULTS / "oof"
TEST_DIR = RESULTS / "test"
PARAMS_DIR = RESULTS / "params"
FIGURES = ROOT / "figures"

# --- Column roles (from the Milestone 2 dataset review) ---------------------
ID_COLS = ["CustomerId", "Surname"]          # dropped before modelling
TARGET = "Exited"                            # 1 = left the bank
NUMERIC = ["CreditScore", "Age", "Tenure", "Balance",
           "NumOfProducts", "EstimatedSalary"]
CATEGORICAL = ["Geography", "Gender"]
BINARY = ["HasCrCard", "IsActiveMember"]

# --- Evaluation settings ----------------------------------------------------
TEST_SIZE = 0.20
N_SPLITS = 5
N_REPEATS = 3
BUDGETS = [0.05, 0.10, 0.20]                 # share of customers contacted
