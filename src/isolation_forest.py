"""
isolation_forest.py
-------------------
Isolation Forest anomaly detector for vehicle OBD-II telemetry.

Isolation Forest (Liu et al., 2008) isolates anomalies by building random
trees: abnormal readings — sensor faults, overheating, fuelling errors —
require fewer splits to isolate than normal operating points, yielding
lower anomaly scores.

Tuning philosophy (inspired by calibration test campaigns):
  - contamination set to realistic fault rate (~4.7 % of combined dataset)
  - n_estimators=200 for stable score estimates at low anomaly fractions
  - max_features uses all engineered channels (no feature subsetting)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score,
    confusion_matrix, classification_report,
)
import joblib
from pathlib import Path
import warnings


CONTAMINATION = 0.047      # ~400 / (8000 + 400)
MODEL_PATH    = "models/isolation_forest.pkl"
THRESHOLD_PATH = "models/if_threshold.txt"


def train_isolation_forest(
    X_train: np.ndarray,
    contamination: float = CONTAMINATION,
    n_estimators: int = 200,
    random_state: int = 42,
) -> IsolationForest:
    """
    Fit Isolation Forest on normal training data.
    
    Parameters
    ----------
    X_train      : scaled feature matrix (normal samples only for unsupervised training)
    contamination: expected anomaly fraction
    n_estimators : number of trees
    """
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples="auto",
        contamination=contamination,
        max_features=1.0,
        bootstrap=False,
        random_state=random_state,
        n_jobs=-1,
    )
    print(f"[IF] Training on {X_train.shape[0]} samples, {X_train.shape[1]} features …")
    model.fit(X_train)
    print("[IF] Training complete.")
    return model


def get_anomaly_scores(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """
    Return decision scores: more negative = more anomalous.
    Negated here so higher score = more anomalous (intuitive convention).
    """
    return -model.decision_function(X)        # higher → more anomalous


def predict(model: IsolationForest, X: np.ndarray, threshold: float = None) -> np.ndarray:
    """
    Binary predictions using either model default threshold or a custom one.
    Returns 1 for anomaly, 0 for normal.
    """
    if threshold is None:
        raw_pred = model.predict(X)           # sklearn: -1 anomaly, 1 normal
        return (raw_pred == -1).astype(int)
    scores = get_anomaly_scores(model, X)
    return (scores >= threshold).astype(int)


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    label: str = "Isolation Forest",
) -> dict:
    """Compute and print a comprehensive evaluation report."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "precision":  precision_score(y_true, y_pred, zero_division=0),
        "recall":     recall_score(y_true, y_pred, zero_division=0),
        "f1":         f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":    roc_auc_score(y_true, scores),
        "pr_auc":     average_precision_score(y_true, scores),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    print(f"\n{'='*55}")
    print(f"  {label} — Evaluation Report")
    print(f"{'='*55}")
    print(f"  Precision  : {metrics['precision']:.4f}")
    print(f"  Recall     : {metrics['recall']:.4f}")
    print(f"  F1 Score   : {metrics['f1']:.4f}")
    print(f"  ROC-AUC    : {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC     : {metrics['pr_auc']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"             Pred Normal  Pred Anomaly")
    print(f"  True Normal   {tn:>5}        {fp:>5}")
    print(f"  True Anomaly  {fn:>5}        {tp:>5}")
    print(f"{'='*55}\n")
    print(classification_report(y_true, y_pred, target_names=["normal", "anomaly"]))

    return metrics


def find_optimal_threshold(
    scores: np.ndarray,
    y_true: np.ndarray,
    metric: str = "f1",
) -> float:
    """
    Grid-search the anomaly score threshold that maximises `metric` on
    the validation set. For deployment, fix this threshold to avoid look-ahead bias.
    """
    candidates = np.percentile(scores, np.arange(85, 99.5, 0.5))
    best_score, best_thresh = -np.inf, candidates[0]
    for thresh in candidates:
        preds = (scores >= thresh).astype(int)
        if metric == "f1":
            s = f1_score(y_true, preds, zero_division=0)
        elif metric == "recall":
            s = recall_score(y_true, preds, zero_division=0)
        else:
            s = precision_score(y_true, preds, zero_division=0)
        if s > best_score:
            best_score, best_thresh = s, thresh
    print(f"[IF] Optimal threshold ({metric}={best_score:.4f}): {best_thresh:.6f}")
    return float(best_thresh)


def save_model(model: IsolationForest, path: str = MODEL_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"[IF] Model saved → {path}")


def load_model(path: str = MODEL_PATH) -> IsolationForest:
    return joblib.load(path)


def save_threshold(threshold: float, path: str = THRESHOLD_PATH):
    Path(path).write_text(str(threshold))


def load_threshold(path: str = THRESHOLD_PATH) -> float:
    return float(Path(path).read_text().strip())
