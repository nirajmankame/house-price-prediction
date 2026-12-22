"""Train a Ridge/Linear Regression house price model using only NumPy and Pandas."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import TARGET_COL, fit_transform, run_eda, transform

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "housing.csv"
MODEL_PATH = BASE_DIR / "models" / "model.json"


def train_test_split(df: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(df))
    rng.shuffle(indices)
    split = int(len(df) * (1 - test_ratio))
    return df.iloc[indices[:split]].reset_index(drop=True), df.iloc[indices[split:]].reset_index(drop=True)


def fit_ridge_normal_equation(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> tuple[float, np.ndarray]:
    """Closed-form Ridge regression solution (intercept is not regularized)."""
    n_samples, n_features = X.shape
    X_b = np.column_stack([np.ones(n_samples), X])
    reg = np.eye(n_features + 1) * alpha
    reg[0, 0] = 0.0
    theta = np.linalg.solve(X_b.T @ X_b + reg, X_b.T @ y)
    return float(theta[0]), theta[1:]


def fit_gradient_descent(
    X: np.ndarray, y: np.ndarray, lr: float = 0.05, epochs: int = 1200, alpha: float = 1.0
) -> tuple[float, np.ndarray]:
    """Batch gradient descent for Ridge regression."""
    n_samples, n_features = X.shape
    bias = 0.0
    weights = np.zeros(n_features, dtype=float)

    for _ in range(epochs):
        preds = X @ weights + bias
        errors = preds - y
        db = float(np.mean(errors))
        dw = (X.T @ errors + alpha * weights) / n_samples
        bias -= lr * db
        weights -= lr * dw

    return bias, weights


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    residuals = y_true - y_pred
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    run_eda(df)

    train_df, test_df = train_test_split(df, test_ratio=0.2, seed=42)
    X_train, y_train, artifacts = fit_transform(train_df)
    X_test = transform(test_df, artifacts)
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)

    bias_ne, weights_ne = fit_ridge_normal_equation(X_train, y_train, alpha=1.0)
    preds_ne = X_test @ weights_ne + bias_ne
    metrics_ne = evaluate(y_test, preds_ne)

    bias_gd, weights_gd = fit_gradient_descent(X_train, y_train, lr=0.05, epochs=1200, alpha=1.0)
    preds_gd = X_test @ weights_gd + bias_gd
    metrics_gd = evaluate(y_test, preds_gd)

    print("=== Test Set Evaluation ===")
    print(f"Normal Equation Ridge -> MAE: {metrics_ne['MAE']:,.0f} | RMSE: {metrics_ne['RMSE']:,.0f} | R2: {metrics_ne['R2']:.4f}")
    print(f"Gradient Descent Ridge -> MAE: {metrics_gd['MAE']:,.0f} | RMSE: {metrics_gd['RMSE']:,.0f} | R2: {metrics_gd['R2']:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "bias": bias_ne,
        "weights": weights_ne.tolist(),
        "metrics": metrics_ne,
        "artifacts": artifacts.to_dict(),
    }
    MODEL_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved model artifact to {MODEL_PATH}")


if __name__ == "__main__":
    main()
