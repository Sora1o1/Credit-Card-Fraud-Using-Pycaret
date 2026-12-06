"""
Reproducible training and evaluation pipeline for Credit Card Fraud Detection.

Supports both the Kaggle Credit Card Fraud dataset (Time, V1-V28, Amount, Class)
and synthetic imbalanced datasets for offline verification and CI testing.
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: List[str] = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


class TransactionPreprocessor(BaseEstimator, TransformerMixin):
    """Derive scale-robust Time and Amount features while preserving PCA components."""

    def __init__(self, expected_columns: Optional[List[str]] = None):
        self.expected_columns = expected_columns or FEATURE_COLUMNS

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TransactionPreprocessor":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.expected_columns)
        for col in self.expected_columns:
            if col not in df.columns:
                df[col] = 0.0

        ordered = df[self.expected_columns].astype(float).copy()
        ordered["Amount_log1p"] = np.log1p(ordered["Amount"].clip(lower=0.0))
        hours = (ordered["Time"] % 86400.0) / 3600.0
        ordered["Time_hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        ordered["Time_hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        return ordered.values


def generate_synthetic_fraud_data(
    n_samples: int = 2000,
    fraud_ratio: float = 0.02,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic imbalanced dataset matching the Kaggle schema."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=28,
        n_informative=12,
        n_redundant=6,
        weights=[1.0 - fraud_ratio, fraud_ratio],
        class_sep=1.4,
        flip_y=0.005,
        random_state=random_state,
    )
    rng = np.random.default_rng(random_state)
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172800, size=n_samples)))
    base_amounts = rng.lognormal(mean=3.5, sigma=1.1, size=n_samples)
    df["Amount"] = np.where(y == 1, base_amounts * 2.5, base_amounts)
    df["Class"] = y.astype(int)
    return df[FEATURE_COLUMNS + ["Class"]]


def build_pipeline(model_type: str = "random_forest", random_state: int = 42) -> Pipeline:
    """Build a preprocessing + classification pipeline for imbalanced fraud detection."""
    if model_type == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_type == "logistic_regression":
        clf = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return Pipeline(
        [
            ("preprocessor", TransactionPreprocessor()),
            ("scaler", StandardScaler()),
            ("classifier", clf),
        ]
    )


def find_optimal_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> float:
    """Select the probability threshold that maximizes F1 score on the PR curve."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    if len(thresholds) == 0:
        return 0.5
    denom = precisions[:-1] + recalls[:-1]
    f1_scores = np.divide(
        2.0 * precisions[:-1] * recalls[:-1],
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def evaluate_cross_validation(
    df: pd.DataFrame,
    model_type: str = "random_forest",
    n_splits: int = 5,
    threshold: Optional[float] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run stratified K-fold cross-validation and return aggregated metrics."""
    X = df[FEATURE_COLUMNS]
    y = df["Class"].astype(int).values

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(df), dtype=float)

    for train_idx, val_idx in skf.split(X, y):
        pipeline = build_pipeline(model_type=model_type, random_state=random_state)
        pipeline.fit(X.iloc[train_idx], y[train_idx])
        oof_probs[val_idx] = pipeline.predict_proba(X.iloc[val_idx])[:, 1]

    effective_threshold = find_optimal_threshold(y, oof_probs) if threshold is None else float(threshold)
    oof_preds = (oof_probs >= effective_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, oof_preds, labels=[0, 1]).ravel()

    return {
        "model_type": model_type,
        "n_splits": n_splits,
        "threshold": round(effective_threshold, 4),
        "n_samples": int(len(df)),
        "n_fraud": int(y.sum()),
        "precision": round(float(precision_score(y, oof_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y, oof_preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y, oof_preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y, oof_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def train_and_save(
    df: pd.DataFrame,
    output_path: str = "models/fraud_detector_v1.pkl",
    model_type: str = "random_forest",
    n_splits: int = 5,
    threshold: Optional[float] = None,
    random_state: int = 42,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Evaluate via stratified CV, fit on full data, and persist the model artifact."""
    metrics = evaluate_cross_validation(
        df,
        model_type=model_type,
        n_splits=n_splits,
        threshold=threshold,
        random_state=random_state,
    )

    pipeline = build_pipeline(model_type=model_type, random_state=random_state)
    pipeline.fit(df[FEATURE_COLUMNS], df["Class"].astype(int).values)

    target_file = Path(output_path)
    target_file.parent.mkdir(parents=True, exist_ok=True)
    with open(target_file, "wb") as f:
        pickle.dump(pipeline, f)

    metrics_file = target_file.with_suffix(".metrics.json")
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return pipeline, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate fraud detection model.")
    parser.add_argument("--data", type=str, default="creditcard.csv", help="Path to creditcard.csv")
    parser.add_argument("--output", type=str, default="models/fraud_detector_v1.pkl", help="Output model path")
    parser.add_argument("--model", type=str, default="random_forest", choices=["random_forest", "logistic_regression"])
    parser.add_argument("--splits", type=int, default=5, help="Stratified CV folds")
    parser.add_argument("--threshold", type=float, default=None, help="Classification threshold (auto-tuned for F1 if omitted)")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data when CSV is unavailable")
    args = parser.parse_args()

    data_path = Path(args.data)
    if args.synthetic or not data_path.exists():
        if not args.synthetic:
            print(f"Dataset '{data_path}' not found; running with synthetic imbalanced data.")
        df = generate_synthetic_fraud_data()
    else:
        df = pd.read_csv(data_path)

    _, metrics = train_and_save(
        df=df,
        output_path=args.output,
        model_type=args.model,
        n_splits=args.splits,
        threshold=args.threshold,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
