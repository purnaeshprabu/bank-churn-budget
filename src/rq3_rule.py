# RQ3 calibration and threshold procedure, shared by 04_rq3_calibration and 05_final_test.
# Functions copied unchanged from Tumi's notebook (04_rq3_calibration) so the final test applies the same procedure.

import numpy as np
from scipy.special import logit
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import cross_val_predict

from src.config import SEED


def select_f1_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    # The final precision/recall values have no matching threshold
    f1_values = (2 * precision[:-1] * recall[:-1]
                 / (precision[:-1] + recall[:-1] + 1e-12))
    best_index = np.argmax(f1_values)
    return thresholds[best_index]


def fit_calibrators(inner_oof, y_train):
    """Fit sigmoid and isotonic calibration mappings."""
    clipped = np.clip(inner_oof, 1e-6, 1 - 1e-6)
    inner_logit = logit(clipped).reshape(-1, 1)
    sigmoid = LogisticRegression(random_state=SEED, max_iter=2000)
    sigmoid.fit(inner_logit, y_train)
    isotonic = IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(inner_oof, y_train)
    return sigmoid, isotonic


def transform_probabilities(probabilities, sigmoid, isotonic):
    """Apply calibration mappings to probabilities."""
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return {
        "raw": probabilities,
        "sigmoid": sigmoid.predict_proba(logit(clipped).reshape(-1, 1))[:, 1],
        "isotonic": isotonic.predict(probabilities),
    }

def fit_rq3_rule(pipeline, X_train, y_train, inner_cv):
    inner_oof = cross_val_predict(clone(pipeline), X_train, y_train, cv=inner_cv,
                                  method="predict_proba")[:, 1]
    sigmoid, isotonic = fit_calibrators(inner_oof, y_train)
    fitted = clone(pipeline).fit(X_train, y_train)
    return fitted, sigmoid, isotonic, transform_probabilities(inner_oof, sigmoid, isotonic)
