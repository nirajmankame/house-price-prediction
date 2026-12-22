"""CLI tool to predict house prices using the trained NumPy/Pandas model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import PreprocessArtifacts, transform

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.json"


def predict_price(features: dict) -> float:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found. Run `python src/train.py` first.")

    payload = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    artifacts = PreprocessArtifacts.from_dict(payload["artifacts"])
    weights = np.array(payload["weights"], dtype=float)
    bias = float(payload["bias"])

    df = pd.DataFrame([features])
    X = transform(df, artifacts)
    return float((X @ weights + bias)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict house price from property features.")
    parser.add_argument("--area", type=float, default=1200, help="Area in square feet")
    parser.add_argument("--bedrooms", type=int, default=3)
    parser.add_argument("--bathrooms", type=int, default=2)
    parser.add_argument("--age", type=float, default=5, help="Age of property in years")
    parser.add_argument("--parking", type=int, default=1, help="Number of parking spaces")
    parser.add_argument("--location", type=str, default="Nerul", choices=["Nerul", "Vashi", "Panvel", "Kharghar", "Belapur"])
    parser.add_argument("--furnishing", type=str, default="Semi-Furnished", choices=["Furnished", "Semi-Furnished", "Unfurnished"])
    args = parser.parse_args()

    features = {
        "area_sqft": args.area,
        "bedrooms": args.bedrooms,
        "bathrooms": args.bathrooms,
        "age_years": args.age,
        "parking_spaces": args.parking,
        "location": args.location,
        "furnishing": args.furnishing,
    }
    estimate = predict_price(features)
    print(f"Input features: {features}")
    print(f"Estimated price: INR {estimate:,.0f}")


if __name__ == "__main__":
    main()
