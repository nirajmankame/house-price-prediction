"""Exploratory Data Analysis and preprocessing utilities using NumPy and Pandas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

TARGET_COL = "price"
NUMERIC_FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years", "parking_spaces"]
CATEGORICAL_FEATURES = ["location", "furnishing"]


@dataclass
class PreprocessArtifacts:
    numeric_medians: Dict[str, float]
    categorical_modes: Dict[str, str]
    feature_columns: List[str]
    means: Dict[str, float]
    stds: Dict[str, float]

    def to_dict(self) -> dict:
        return {
            "numeric_medians": self.numeric_medians,
            "categorical_modes": self.categorical_modes,
            "feature_columns": self.feature_columns,
            "means": self.means,
            "stds": self.stds,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PreprocessArtifacts":
        return cls(
            numeric_medians=data["numeric_medians"],
            categorical_modes=data["categorical_modes"],
            feature_columns=data["feature_columns"],
            means=data["means"],
            stds=data["stds"],
        )


def run_eda(df: pd.DataFrame) -> None:
    """Print concise exploratory data analysis summary."""
    print("=== Dataset Overview ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nMissing values per column:")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if missing.any() else "None")

    print("\nNumeric summary:")
    print(df[NUMERIC_FEATURES + ([TARGET_COL] if TARGET_COL in df.columns else [])].describe().round(2).to_string())

    if TARGET_COL in df.columns:
        print("\nCorrelation with target (price):")
        corr = df[NUMERIC_FEATURES + [TARGET_COL]].corr(numeric_only=True)[TARGET_COL].sort_values(ascending=False)
        print(corr.round(3).to_string())

    print("\nCategorical distributions:")
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            print(f"- {col}: {df[col].value_counts(dropna=True).to_dict()}")
    print()


def fit_transform(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, PreprocessArtifacts]:
    """Fit preprocessing statistics on training data and return scaled (X, y, artifacts)."""
    work = df.copy()
    numeric_medians: Dict[str, float] = {}
    categorical_modes: Dict[str, str] = {}

    for col in NUMERIC_FEATURES:
        median = float(work[col].median())
        numeric_medians[col] = median
        work[col] = work[col].fillna(median)

    for col in CATEGORICAL_FEATURES:
        mode = str(work[col].mode(dropna=True).iloc[0])
        categorical_modes[col] = mode
        work[col] = work[col].fillna(mode)

    X_df = pd.get_dummies(
        work[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        columns=CATEGORICAL_FEATURES,
        dtype=float,
    )
    feature_columns = list(X_df.columns)

    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for col in feature_columns:
        mu = float(X_df[col].mean())
        sigma = float(X_df[col].std(ddof=0))
        if sigma == 0.0:
            sigma = 1.0
        means[col] = mu
        stds[col] = sigma
        X_df[col] = (X_df[col] - mu) / sigma

    artifacts = PreprocessArtifacts(
        numeric_medians=numeric_medians,
        categorical_modes=categorical_modes,
        feature_columns=feature_columns,
        means=means,
        stds=stds,
    )
    y = work[TARGET_COL].to_numpy(dtype=float)
    return X_df.to_numpy(dtype=float), y, artifacts


def transform(df: pd.DataFrame, artifacts: PreprocessArtifacts) -> np.ndarray:
    """Transform validation/test/inference data using fitted training artifacts."""
    work = df.copy()

    for col in NUMERIC_FEATURES:
        work[col] = work[col].fillna(artifacts.numeric_medians[col])

    for col in CATEGORICAL_FEATURES:
        work[col] = work[col].fillna(artifacts.categorical_modes[col])

    X_df = pd.get_dummies(
        work[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        columns=CATEGORICAL_FEATURES,
        dtype=float,
    )
    X_df = X_df.reindex(columns=artifacts.feature_columns, fill_value=0.0)

    for col in artifacts.feature_columns:
        X_df[col] = (X_df[col] - artifacts.means[col]) / artifacts.stds[col]

    return X_df.to_numpy(dtype=float)
