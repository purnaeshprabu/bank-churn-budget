"""Shared evaluation harness for the budget-constrained churn project.

Every experiment imports from here, so all models share the same data
preparation, train/test split, CV folds, preprocessing and metrics.

Typical use in an RQ notebook
-----------------------------
    from src.harness import *
    X, y = get_train()                                   # 8,000 training rows only
    pipe = make_pipeline(LogisticRegression(max_iter=1000), scale=True)
    res = run_oof(pipe, X, y, name="lr__ordinary")       # saves results/oof/lr__ordinary.csv
    res.summary                                          # mean ± SD across the 15 folds

Rules this module enforces
--------------------------
* The test split is frozen in data/test_ids.csv and only get_test(confirm="FINAL")
  returns those rows.
* Preprocessing lives inside the Pipeline, so it is re-fitted on every training fold.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (average_precision_score, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (BINARY, BUDGETS, CATEGORICAL, DATA_RAW, ID_COLS,
                        N_REPEATS, N_SPLITS, NUMERIC, OOF_DIR, PARAMS_DIR,
                        SEED, TARGET, TEST_IDS, TEST_SIZE)

ROW_ID = "CustomerId"   # unique per customer; used as the row index everywhere


# =============================================================================
# 1. Loading and validation
# =============================================================================

def load_raw(path=DATA_RAW) -> pd.DataFrame:
    """Read the CSV exactly as downloaded from Kaggle."""
    return pd.read_csv(path)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Run the data-quality checks from Milestone 2. Returns one row per check.

    Raises ValueError if any check fails, so a broken file stops every notebook.
    """
    expected_cols = ID_COLS + NUMERIC + CATEGORICAL + BINARY + [TARGET]
    checks = [
        ("10,000 rows", len(df) == 10_000),
        ("13 expected columns", sorted(df.columns) == sorted(expected_cols)),
        ("no missing values", int(df.isna().sum().sum()) == 0),
        ("no duplicate rows", int(df.duplicated().sum()) == 0),
        ("CustomerId unique", df[ROW_ID].is_unique),
        ("CreditScore in 300-900", df.CreditScore.between(300, 900).all()),
        ("Age in 18-100", df.Age.between(18, 100).all()),
        ("Tenure in 0-10", df.Tenure.between(0, 10).all()),
        ("Balance >= 0", (df.Balance >= 0).all()),
        ("NumOfProducts in 1-4", df.NumOfProducts.between(1, 4).all()),
        ("EstimatedSalary > 0", (df.EstimatedSalary > 0).all()),
        ("binary columns are 0/1",
         all(set(df[c].unique()) <= {0, 1} for c in BINARY + [TARGET])),
        ("Geography = France/Germany/Spain",
         set(df.Geography) == {"France", "Germany", "Spain"}),
        ("Gender = Female/Male", set(df.Gender) == {"Female", "Male"}),
        ("2,037 churners (20.37%)", int(df[TARGET].sum()) == 2037),
    ]
    report = pd.DataFrame(checks, columns=["check", "passed"])
    if not report.passed.all():
        failed = report.loc[~report.passed, "check"].tolist()
        raise ValueError(f"Data validation failed: {failed}")
    return report


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Fixed, non-learned preparation: index by CustomerId, drop identifiers,
    set column types. Nothing here is estimated from the data."""
    df = df.set_index(ROW_ID, drop=True)
    X = df[NUMERIC + CATEGORICAL + BINARY].copy()
    X[NUMERIC] = X[NUMERIC].astype(float)
    X[BINARY] = X[BINARY].astype(int)
    X[CATEGORICAL] = X[CATEGORICAL].astype("category")
    y = df[TARGET].astype(int)
    return X, y


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load, validate and prepare all 10,000 rows (train + test)."""
    df = load_raw()
    validate(df)
    return prepare(df)


# =============================================================================
# 2. Frozen train/test split
# =============================================================================

def make_split(force: bool = False) -> pd.Index:
    """Create the stratified 80/20 split once and save the test CustomerIds.

    The saved file is the source of truth: once data/test_ids.csv is committed,
    every member gets the identical split regardless of library versions.
    """
    if TEST_IDS.exists() and not force:
        return pd.Index(pd.read_csv(TEST_IDS)[ROW_ID])
    X, y = load_data()
    _, X_test = train_test_split(X, test_size=TEST_SIZE, stratify=y,
                                 random_state=SEED)
    ids = X_test.index.sort_values()
    pd.DataFrame({ROW_ID: ids}).to_csv(TEST_IDS, index=False)
    return ids


def get_train() -> tuple[pd.DataFrame, pd.Series]:
    """The 8,000 training rows. Use these for ALL tuning, CV and model choice."""
    X, y = load_data()
    test_ids = make_split()
    mask = ~X.index.isin(test_ids)
    X_tr, y_tr = X[mask], y[mask]
    assert not X_tr.index.isin(test_ids).any(), "test rows leaked into training"
    return X_tr, y_tr


def get_test(confirm: str = "") -> tuple[pd.DataFrame, pd.Series]:
    """The 2,000 held-out rows. Only for 05_final_test.ipynb, after the freeze."""
    if confirm != "FINAL":
        raise PermissionError(
            'The test set is locked. Use get_test(confirm="FINAL") only in '
            "05_final_test.ipynb, after the freeze meeting.")
    X, y = load_data()
    test_ids = make_split()
    mask = X.index.isin(test_ids)
    return X[mask], y[mask]


# =============================================================================
# 3. Cross-validation folds
# =============================================================================

def get_cv(n_splits: int = N_SPLITS, n_repeats: int = N_REPEATS):
    """Repeated stratified K-fold used for comparing models (default 5 x 3)."""
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=SEED)


def get_tuning_cv():
    """Single 5-fold stratified CV used inside hyperparameter searches."""
    from sklearn.model_selection import StratifiedKFold
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def iter_folds(X: pd.DataFrame, y: pd.Series, cv=None):
    """Yield (repeat, fold, train_positions, val_positions)."""
    cv = cv or get_cv()
    n_splits = cv.get_n_splits() // getattr(cv, "n_repeats", 1)
    for i, (tr, va) in enumerate(cv.split(X, y)):
        yield i // n_splits, i % n_splits, tr, va


# =============================================================================
# 4. Preprocessing (learned steps, fitted inside each fold)
# =============================================================================

def make_preprocessor(scale: bool = True) -> ColumnTransformer:
    """One-hot encode Geography and Gender; optionally scale numeric columns.

    scale=True for Logistic Regression and other distance/gradient models;
    scale=False for tree models (scaling changes nothing for them).
    """
    numeric = StandardScaler() if scale else "passthrough"
    ct = ColumnTransformer(
        [("num", numeric, NUMERIC),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
          CATEGORICAL),
         ("bin", "passthrough", BINARY)],
        verbose_feature_names_out=False,
    )
    return ct.set_output(transform="pandas")   # keep column names for importances


def make_pipeline(model, scale: bool = True) -> Pipeline:
    """Preprocessor + model. Always pass this (not a bare model) to CV or search."""
    return Pipeline([("prep", make_preprocessor(scale=scale)), ("model", model)])


# =============================================================================
# 5. Metrics
# =============================================================================

def get_scores(model, X) -> np.ndarray:
    """Churn scores from any fitted model: probability if available,
    otherwise decision function, otherwise raw predictions (ranking models)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return np.asarray(model.predict(X), dtype=float)


def n_contacts(n: int, k: float) -> int:
    """Number of customers contacted when the budget is a share k of n."""
    return max(1, int(round(k * n)))


def top_k_mask(scores, k: float) -> np.ndarray:
    """Boolean mask of the top k share by score.

    Ties are broken by original order (stable sort), so results are deterministic.
    """
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind="mergesort")
    mask = np.zeros(len(scores), dtype=bool)
    mask[order[:n_contacts(len(scores), k)]] = True
    return mask


def precision_at_k(y_true, scores, k: float = 0.10) -> float:
    """Share of contacted customers who actually churned."""
    y = np.asarray(y_true)
    return float(y[top_k_mask(scores, k)].mean())


def recall_at_k(y_true, scores, k: float = 0.10) -> float:
    """Share of all churners who were contacted."""
    y = np.asarray(y_true)
    return float(y[top_k_mask(scores, k)].sum() / y.sum())


def lift_at_k(y_true, scores, k: float = 0.10) -> float:
    """precision@k divided by the base churn rate (random selection = 1.0)."""
    return precision_at_k(y_true, scores, k) / float(np.mean(y_true))


def budget_metrics(y_true, scores, budgets=BUDGETS) -> dict:
    """Fixed-budget regime: precision, recall and lift at each budget."""
    out = {}
    for k in budgets:
        tag = f"{int(round(k * 100))}"
        out[f"prec@{tag}"] = precision_at_k(y_true, scores, k)
        out[f"rec@{tag}"] = recall_at_k(y_true, scores, k)
        out[f"lift@{tag}"] = lift_at_k(y_true, scores, k)
    return out


def ranking_metrics(y_true, scores) -> dict:
    """Threshold-free summary metrics."""
    return {"roc_auc": roc_auc_score(y_true, scores),
            "ap": average_precision_score(y_true, scores)}


def all_metrics(y_true, scores, budgets=BUDGETS) -> dict:
    return {**ranking_metrics(y_true, scores), **budget_metrics(y_true, scores, budgets)}


def threshold_metrics(y_true, probs, t: float = 0.5) -> dict:
    """Threshold regime: flag everyone with probability >= t.

    Always report n_flagged: a threshold and a budget contact different numbers
    of customers, so they are not directly comparable."""
    y = np.asarray(y_true)
    flag = np.asarray(probs) >= t
    return {"threshold": t,
            "precision": precision_score(y, flag, zero_division=0),
            "recall": recall_score(y, flag, zero_division=0),
            "f1": f1_score(y, flag, zero_division=0),
            "n_flagged": int(flag.sum()),
            "flag_rate": float(flag.mean())}


def best_f1_threshold(y_true, probs) -> float:
    """Threshold that maximises F1 on the given (out-of-fold) predictions."""
    grid = np.unique(np.round(np.asarray(probs), 4))
    f1s = [f1_score(y_true, np.asarray(probs) >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def threshold_for_rate(probs, rate: float = 0.10) -> float:
    """Threshold whose flag rate on these predictions equals `rate`."""
    return float(np.quantile(np.asarray(probs), 1 - rate))


def _p_at_10(y_true, scores):
    return precision_at_k(y_true, scores, 0.10)


# Use as `scoring=p_at_10_scorer` in RandomizedSearchCV / GridSearchCV
p_at_10_scorer = make_scorer(
    _p_at_10, response_method=("predict_proba", "decision_function", "predict"))

# Ready-made scoring dict for searches that compare criteria (RQ2)
SCORERS = {"roc_auc": "roc_auc", "ap": "average_precision", "p_at_10": p_at_10_scorer}


# =============================================================================
# 6. Baselines and uncertainty
# =============================================================================

def random_baseline(y_true, budgets=BUDGETS, n_sims: int = 1000,
                    seed: int = SEED, n_customers: int | None = None) -> pd.DataFrame:
    """Random-selection baseline for the fixed-budget regime.

    Expected precision = base rate, expected recall = k, lift = 1.0.
    The simulated 2.5-97.5% band shows how much a random contact list varies.
    n_customers sets the population size the budget applies to (default len(y_true));
    use 1600 for one validation fold, 2000 for the test set.
    """
    y = np.asarray(y_true)
    n = n_customers or len(y)
    rng = np.random.default_rng(seed)
    rows = []
    for k in budgets:
        m = n_contacts(n, k)
        sims = np.array([y[rng.choice(len(y), m, replace=False)].mean()
                         for _ in range(n_sims)])
        rows.append({"budget": k, "n_contacted": m,
                     "expected_precision": y.mean(), "expected_recall": k,
                     "expected_lift": 1.0,
                     "precision_lo": np.percentile(sims, 2.5),
                     "precision_hi": np.percentile(sims, 97.5)})
    return pd.DataFrame(rows)


def bootstrap_ci(y_true, scores, metric, n_boot: int = 1000,
                 seed: int = SEED, alpha: float = 0.05) -> tuple[float, float, float]:
    """(point estimate, lower, upper) by resampling customers with replacement.

    `metric` is any function metric(y, scores), e.g.
    lambda y, s: precision_at_k(y, s, 0.10)."""
    y, s = np.asarray(y_true), np.asarray(scores)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        stats.append(metric(y[idx], s[idx]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y, s)), float(lo), float(hi)


# =============================================================================
# 7. Out-of-fold runner
# =============================================================================

@dataclass
class OOFResult:
    name: str
    fold_metrics: pd.DataFrame     # one row per (repeat, fold)
    oof: pd.DataFrame              # row_id, repeat, fold, y, p

    @property
    def summary(self) -> pd.DataFrame:
        """Mean and SD of each metric across folds."""
        m = self.fold_metrics.drop(columns=["repeat", "fold"])
        return pd.DataFrame({"mean": m.mean(), "sd": m.std(ddof=1)}).T

    def summary_row(self, digits: int = 3) -> pd.Series:
        """One 'mean ± sd' string per metric, ready for a comparison table."""
        s = self.summary
        return pd.Series({c: f"{s.at['mean', c]:.{digits}f} ± {s.at['sd', c]:.{digits}f}"
                          for c in s.columns}, name=self.name)


def run_oof(pipeline, X: pd.DataFrame, y: pd.Series, name: str, cv=None,
            fit_params_fn=None, save: bool = True, verbose: bool = True) -> OOFResult:
    """Fit a fresh copy of `pipeline` on every training fold, score the
    validation fold, and collect out-of-fold (OOF) predictions.

    name           file stem, convention "<family>__<variant>", e.g. "lgbm__weighted"
    fit_params_fn  optional f(X_fold_train, y_fold_train) -> dict of fit kwargs,
                   e.g. {"model__group": [...]} for ranking objectives
    save           write results/oof/<name>.csv (columns row_id, repeat, fold, y, p)
    """
    fold_rows, oof_parts = [], []
    for rep, fold, tr, va in iter_folds(X, y, cv):
        model = clone(pipeline)
        fit_kw = fit_params_fn(X.iloc[tr], y.iloc[tr]) if fit_params_fn else {}
        model.fit(X.iloc[tr], y.iloc[tr], **fit_kw)
        p = get_scores(model, X.iloc[va])
        yv = y.iloc[va].to_numpy()
        fold_rows.append({"repeat": rep, "fold": fold, **all_metrics(yv, p)})
        oof_parts.append(pd.DataFrame({"row_id": X.index[va], "repeat": rep,
                                       "fold": fold, "y": yv, "p": p}))
    res = OOFResult(name, pd.DataFrame(fold_rows), pd.concat(oof_parts, ignore_index=True))
    if save:
        OOF_DIR.mkdir(parents=True, exist_ok=True)
        res.oof.to_csv(OOF_DIR / f"{name}.csv", index=False)
    if verbose:
        s = res.summary
        print(f"{name}: ROC-AUC {s.at['mean', 'roc_auc']:.3f} ± {s.at['sd', 'roc_auc']:.3f} | "
              f"AP {s.at['mean', 'ap']:.3f} | prec@10 {s.at['mean', 'prec@10']:.3f} "
              f"± {s.at['sd', 'prec@10']:.3f} | {len(res.fold_metrics)} folds")
    return res


def ranking_groups(group_size: int | None = None):
    """fit_params_fn for learning-to-rank models (LGBMRanker / XGBRanker).

    Splits each training fold into consecutive query groups of `group_size` rows
    (None = the whole fold is one group). Rows arrive in dataset order, which is
    unrelated to churn, so consecutive chunks behave like random groups.
    Use: run_oof(pipe, X, y, name, fit_params_fn=ranking_groups(500))
    """
    def _fit_params(X_fold, y_fold):
        n = len(X_fold)
        size = group_size or n
        groups = [size] * (n // size) + ([n % size] if n % size else [])
        return {"model__group": groups}
    return _fit_params


def load_oof(name: str) -> pd.DataFrame:
    """Read saved OOF predictions written by run_oof."""
    return pd.read_csv(OOF_DIR / f"{name}.csv")


def compare_table(results: list[OOFResult], digits: int = 3) -> pd.DataFrame:
    """Stack summary rows of several runs into one 'mean ± sd' table."""
    return pd.DataFrame([r.summary_row(digits) for r in results])


def paired_difference(a: OOFResult, b: OOFResult, metric: str = "prec@10") -> dict:
    """Fold-by-fold difference a - b. Valid because every run uses the same folds."""
    keys = ["repeat", "fold"]
    m = a.fold_metrics[keys + [metric]].merge(b.fold_metrics[keys + [metric]],
                                             on=keys, suffixes=("_a", "_b"))
    d = m[f"{metric}_a"] - m[f"{metric}_b"]
    return {"metric": metric, "a": a.name, "b": b.name,
            "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
            "a_wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
            "n_folds": len(d)}


# =============================================================================
# 8. Saving tuned parameters
# =============================================================================

def save_params(name: str, params: dict) -> None:
    """Write tuned hyperparameters to results/params/<name>.json."""
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    clean = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
    (PARAMS_DIR / f"{name}.json").write_text(json.dumps(clean, indent=2))


def load_params(name: str) -> dict:
    return json.loads((PARAMS_DIR / f"{name}.json").read_text())


# =============================================================================
# 9. Figure helpers (one shared style for the report)
# =============================================================================

# Fixed categorical order: series 1, 2, 3 ... always get these colors, never cycled
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BASELINE_STYLE = dict(ls="--", color=INK_2, lw=1.2)   # random baseline everywhere


def set_plot_style() -> None:
    """Apply the shared figure style. Call once at the top of each notebook."""
    import matplotlib as mpl
    from cycler import cycler
    mpl.rcParams.update({
        "axes.prop_cycle": cycler(color=PALETTE),
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": INK_2, "ytick.color": INK_2,
        "lines.linewidth": 2, "font.size": 10, "axes.titlesize": 11,
        "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })

def gains_curve(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    """(share contacted, share of churners found) for a cumulative gains chart."""
    y = np.asarray(y_true)[np.argsort(-np.asarray(scores), kind="mergesort")]
    contacted = np.arange(1, len(y) + 1) / len(y)
    found = np.cumsum(y) / y.sum()
    return np.r_[0, contacted], np.r_[0, found]


def plot_gains(curves: dict, ax=None, budgets=BUDGETS, title="Cumulative gains"):
    """curves = {"label": (y_true, scores), ...}. Random baseline drawn grey dashed."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(6, 4.5))[1]
    for label, (yt, s) in curves.items():
        ax.plot(*gains_curve(yt, s), label=label)
    ax.plot([0, 1], [0, 1], label="Random selection", **BASELINE_STYLE)
    for k in budgets:
        ax.axvline(k, color=GRID, lw=1, zorder=0)
    ax.set(xlabel="Share of customers contacted", ylabel="Share of churners found",
           xlim=(0, 1), ylim=(0, 1), title=title)
    ax.legend(frameon=False, loc="lower right")
    return ax


