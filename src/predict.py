"""Prediction module for trained Steel Plates Fault classification models.

Provides input validation, schema enforcement, single-record prediction,
and batch CSV/DataFrame prediction with class probability estimates.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import FEATURE_COLUMNS, PROJECT_ROOT

logger = logging.getLogger(__name__)
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_fault_classifier.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"


def load_model_and_metadata(
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> Tuple[Any, Dict[str, Any]]:
    """Load the saved classification pipeline and its JSON metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run 'python -m src.train_model' first."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {metadata_path}. Run 'python -m src.train_model' first."
        )

    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


def validate_prediction_input(
    input_df: pd.DataFrame,
    expected_features: list[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Validate and reorder feature columns before inference.

    Raises ``ValueError`` with clear beginner-friendly messages when required
    columns are missing, non-numeric, empty, or contain infinite values.
    """
    if input_df is None or input_df.empty:
        raise ValueError("Input data is empty. Provide at least one row of measurements.")

    missing = [col for col in expected_features if col not in input_df.columns]
    if missing:
        raise ValueError(
            f"Input is missing {len(missing)} required feature column(s): {missing}"
        )

    validated = input_df[expected_features].copy()

    non_numeric_errors = []
    for col in expected_features:
        converted = pd.to_numeric(validated[col], errors="coerce")
        # Flag cells that had non-null strings that failed conversion to numbers.
        became_nan = converted.isna() & validated[col].notna()
        if became_nan.any():
            non_numeric_errors.append(col)
        validated[col] = converted

    if non_numeric_errors:
        raise ValueError(
            f"Non-numeric values detected in feature column(s): {non_numeric_errors}"
        )

    if np.isinf(validated.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values (inf / -inf) are not allowed in input measurements.")

    return validated


def predict_batch(
    input_df: pd.DataFrame,
    model: Any | None = None,
    metadata: Dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Generate fault category predictions and class probabilities for a DataFrame."""
    if model is None or metadata is None:
        model, metadata = load_model_and_metadata()

    expected_features = metadata.get("feature_columns", FEATURE_COLUMNS)
    X_valid = validate_prediction_input(input_df, expected_features)

    predictions = model.predict(X_valid)
    result_df = input_df.copy()
    result_df["predicted_fault"] = predictions

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_valid)
        classes = list(model.classes_)
        result_df["confidence"] = np.round(proba.max(axis=1), 4)
        for idx, cls in enumerate(classes):
            result_df[f"prob_{cls}"] = np.round(proba[:, idx], 4)

    return result_df


def predict_single(
    feature_values: Dict[str, float],
    model: Any | None = None,
    metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Predict the fault category for a single measurement dictionary."""
    input_df = pd.DataFrame([feature_values])
    pred_df = predict_batch(input_df, model=model, metadata=metadata)
    row = pred_df.iloc[0]

    probabilities = {
        col.replace("prob_", ""): float(row[col])
        for col in pred_df.columns
        if col.startswith("prob_")
    }
    probabilities_sorted = dict(
        sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    )

    return {
        "predicted_fault": str(row["predicted_fault"]),
        "confidence": float(row["confidence"]) if "confidence" in pred_df.columns else None,
        "probabilities": probabilities_sorted,
    }


if __name__ == "__main__":
    from src.preprocessing import load_processed_dataset

    df = load_processed_dataset()
    sample = df[FEATURE_COLUMNS].head(3)
    output = predict_batch(sample)
    cols_to_show = ["predicted_fault"] + (["confidence"] if "confidence" in output.columns else [])
    print("\n=== Sample Predictions (first 3 rows) ===")
    print(output[cols_to_show].to_string())
