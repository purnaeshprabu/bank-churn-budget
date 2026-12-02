"""Kaggle baseline: Simge Erek's churn pipeline, rebuilt for fair comparison.

Source (attribution): Simge Erek, "Churn Prediction using Machine Learning",
Kaggle notebook, https://www.kaggle.com/code/simgeerek/churn-prediction-using-machine-learning
Feature engineering, robust scaler, encoding and tuned hyperparameters below follow
that notebook. Two versions are provided:

* published_features(df)  - her code, applied to a whole DataFrame at once (as published:
                            quantile bins and scaling statistics come from all rows given).
* SimgeFeatures           - the same steps as a scikit-learn transformer, so bins and
                            scaling statistics are learned on training folds only.

One unavoidable deviation in SimgeFeatures: she binned Balance with
qcut(Balance.rank(method="first")), which splits the 36% zero balances across two bins
by row order. Ranks cannot be applied to unseen rows, so SimgeFeatures uses the
training bin edges instead, which puts every zero balance in bin 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

# Her tuned settings (notebook cells "4- Model Tuning")
LGBM_PARAMS = {"colsample_bytree": 0.5, "learning_rate": 0.01,
               "max_depth": 6, "n_estimators": 500}
GB_PARAMS = {"learning_rate": 0.1, "max_depth": 3,
             "n_estimators": 200, "subsample": 1}

# Her published 10-fold CV accuracies, for the fidelity check
PUBLISHED = {"lgbm_tuned": 0.8673, "gb_tuned": 0.8669, "gb_base": 0.8646}

BINS = {"CreditScore": ("NewCreditsScore", 6),
        "Age": ("NewAgeScore", 8),
        "EstimatedSalary": ("NewEstSalaryScore", 10)}
SCALED = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary", "NewTenure"]
COLUMN_ORDER = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
                "IsActiveMember", "EstimatedSalary", "NewTenure", "NewCreditsScore",
                "NewAgeScore", "NewBalanceScore", "NewEstSalaryScore",
                "Gender_Male", "Geography_Germany", "Geography_Spain"]


def robust_scaler(variable: pd.Series) -> pd.Series:
    """Her robust scaler, verbatim logic: (x - median) / IQR, widening the
    quantile range to 5-95% and then 1-99% when the IQR rounds to zero."""
    med, iqr = _robust_stats(variable)
    return round((variable - med) / iqr, 3)


def _robust_stats(variable: pd.Series) -> tuple[float, float]:
    med = variable.median()
    for lo, hi in [(0.25, 0.75), (0.05, 0.95), (0.01, 0.99)]:
        iqr = variable.quantile(hi) - variable.quantile(lo)
        if int(iqr) != 0 or (lo, hi) == (0.01, 0.99):
            return med, iqr
    return med, iqr


def published_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Her preprocessing exactly as published, on raw Kaggle columns.
    Everything is computed from the rows passed in (this is where the leakage is)."""
    df = df.copy()
    df["NewTenure"] = df["Tenure"] / df["Age"]
    df["NewCreditsScore"] = pd.qcut(df["CreditScore"], 6, labels=[1, 2, 3, 4, 5, 6])
    df["NewAgeScore"] = pd.qcut(df["Age"], 8, labels=[1, 2, 3, 4, 5, 6, 7, 8])
    df["NewBalanceScore"] = pd.qcut(df["Balance"].rank(method="first"), 5,
                                    labels=[1, 2, 3, 4, 5])
    df["NewEstSalaryScore"] = pd.qcut(df["EstimatedSalary"], 10,
                                      labels=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    df = pd.get_dummies(df, columns=["Gender", "Geography"], drop_first=True)
    df = df.drop(["CustomerId", "Surname"], axis=1, errors="ignore")
    for col in SCALED:
        df[col] = robust_scaler(df[col])
    y = df.pop("Exited")
    return df[COLUMN_ORDER], y


class SimgeFeatures(BaseEstimator, TransformerMixin):
    """Her preprocessing as a fold-safe transformer.

    fit() learns quantile bin edges and robust-scaling statistics from the
    training rows only; transform() applies them to any rows.
    Input: the harness feature frame (X from get_train()).
    """

    def fit(self, X: pd.DataFrame, y=None):
        X = self._base(X)
        self.edges_ = {}
        for col, (_, q) in BINS.items():
            _, edges = pd.qcut(X[col], q, retbins=True)
            self.edges_[col] = self._open_ends(edges)
        # Balance: training bin edges from her rank-based quintiles
        ranks = pd.qcut(X["Balance"].rank(method="first"), 5, labels=False)
        upper = X["Balance"].groupby(ranks).max().sort_index().to_numpy()
        self.balance_edges_ = np.r_[-np.inf, upper[:-1], np.inf]
        self.scale_ = {col: _robust_stats(X[col]) for col in SCALED}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self._base(X)
        out = X[["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
                 "HasCrCard", "IsActiveMember", "EstimatedSalary", "NewTenure"]].copy()
        for col, (name, q) in BINS.items():
            out[name] = pd.cut(X[col], self.edges_[col], labels=range(1, q + 1))
        out["NewBalanceScore"] = pd.cut(X["Balance"], self.balance_edges_,
                                        labels=range(1, 6), duplicates="drop")
        out["Gender_Male"] = X["Gender"].astype(str).eq("Male")
        out["Geography_Germany"] = X["Geography"].astype(str).eq("Germany")
        out["Geography_Spain"] = X["Geography"].astype(str).eq("Spain")
        for col in SCALED:
            med, iqr = self.scale_[col]
            out[col] = round((out[col] - med) / iqr, 3)
        return out[COLUMN_ORDER]

    @staticmethod
    def _base(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["NewTenure"] = X["Tenure"] / X["Age"]
        return X

    @staticmethod
    def _open_ends(edges: np.ndarray) -> np.ndarray:
        edges = np.unique(edges.astype(float))
        edges[0], edges[-1] = -np.inf, np.inf
        return edges


def make_simge_pipeline(model: str = "lgbm") -> Pipeline:
    """Leakage-free Kaggle baseline: her features + her tuned model."""
    est = (LGBMClassifier(**LGBM_PARAMS, verbose=-1) if model == "lgbm"
           else GradientBoostingClassifier(**GB_PARAMS))
    return Pipeline([("feat", SimgeFeatures()), ("model", est)])
