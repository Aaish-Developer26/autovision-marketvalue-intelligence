from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

INPUT_PATH = DATASET_DIR / "pakwheels_clean.csv"
MODEL_PATH = MODELS_DIR / "pakwheels_model.joblib"
METADATA_PATH = MODELS_DIR / "pakwheels_metadata.json"

NUMERIC_FEATURES = ["VehicleAge", "Mileage", "MileagePerYear", "LogMileage", "EngineCapacity"]
CATEGORICAL_FEATURES = ["Make", "ModelName", "FuelType", "Transmission", "City"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Price"

REFERENCE_YEAR = 2024  # matches clean_pakwheels.py


def build_pipeline():
    numeric_pre = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pre = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pre, NUMERIC_FEATURES),
        ("cat", categorical_pre, CATEGORICAL_FEATURES),
    ], remainder="drop")

    model = LGBMRegressor(
        n_estimators=800,
        learning_rate=0.04,
        num_leaves=63,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
        objective="regression",
        verbose=-1,
    )

    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def main():
    print("=" * 80)
    print("PAKWHEELS PRICE PREDICTION MODEL TRAINING")
    print("=" * 80)

    df = pd.read_csv(INPUT_PATH, low_memory=False)
    df = df[FEATURES + [TARGET]].dropna().copy()
    print(f"Dataset shape: {df.shape}")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    pipeline = build_pipeline()

    start = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - start

    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = r2_score(y_test, preds)

    print(f"\nTraining time : {elapsed:.1f}s")
    print(f"MAE           : PKR {mae:,.0f}")
    print(f"RMSE          : PKR {rmse:,.0f}")
    print(f"R²            : {r2:.4f}")

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

    # Save dropdown metadata
    raw = pd.read_csv(INPUT_PATH, low_memory=False)
    models_by_make = (
        raw.dropna(subset=["Make", "ModelName"])
        .groupby("Make")["ModelName"]
        .apply(lambda x: sorted(x.unique().tolist()))
        .to_dict()
    )
    metadata = {
        "makes": sorted(raw["Make"].dropna().unique().tolist()),
        "models_by_make": models_by_make,
        "fuel_types": sorted(raw["FuelType"].dropna().unique().tolist()),
        "transmissions": sorted(raw["Transmission"].dropna().unique().tolist()),
        "cities": sorted(raw["City"].dropna().unique().tolist()),
        "reference_year": REFERENCE_YEAR,
        "avg_annual_km": int(raw["MileagePerYear"].median()),
        "metrics": {"MAE": round(mae), "RMSE": round(rmse), "R2": round(r2, 4)},
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to: {METADATA_PATH}")


if __name__ == "__main__":
    main()
