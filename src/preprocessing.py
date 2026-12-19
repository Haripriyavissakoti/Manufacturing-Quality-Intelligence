"""Data loading, validation, and preprocessing for the UCI Steel Plates Faults dataset.

Dataset: Steel Plates Faults (UCI ML Repository ID: 198)
URL: https://archive.ics.uci.edu/dataset/198/steel+plates+faults

This module:
1. Downloads the dataset programmatically via ``ucimlrepo``.
2. Preserves the untouched raw dataset inside ``data/raw/``.
3. Validates structure, data types, missing values, duplicates, and target encoding.
4. Decodes the 7 one-hot target columns into a single ``fault_type`` label.
5. Saves the cleaned dataset separately inside ``data/processed/``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

# Project paths resolved relative to this file so scripts work from any directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_DATA_PATH = DATA_RAW_DIR / "steel_plates_faults_raw.csv"
RAW_METADATA_PATH = DATA_RAW_DIR / "dataset_metadata.json"
PROCESSED_DATA_PATH = DATA_PROCESSED_DIR / "steel_plates_faults_processed.csv"
VALIDATION_REPORT_PATH = REPORTS_DIR / "data_validation_summary.json"

UCI_DATASET_ID = 198

# Expected 27 input features from UCI Steel Plates Faults (exact dataset spelling).
FEATURE_COLUMNS: List[str] = [
    "X_Minimum",
    "X_Maximum",
    "Y_Minimum",
    "Y_Maximum",
    "Pixels_Areas",
    "X_Perimeter",
    "Y_Perimeter",
    "Sum_of_Luminosity",
    "Minimum_of_Luminosity",
    "Maximum_of_Luminosity",
    "Length_of_Conveyer",
    "TypeOfSteel_A300",
    "TypeOfSteel_A400",
    "Steel_Plate_Thickness",
    "Edges_Index",
    "Empty_Index",
    "Square_Index",
    "Outside_X_Index",
    "Edges_X_Index",
    "Edges_Y_Index",
    "Outside_Global_Index",
    "LogOfAreas",
    "Log_X_Index",
    "Log_Y_Index",
    "Orientation_Index",
    "Luminosity_Index",
    "SigmoidOfAreas",
]

# Expected 7 mutually exclusive one-hot encoded fault columns.
# Note: "K_Scatch" matches the original UCI dataset spelling (without the second 'r').
TARGET_COLUMNS: List[str] = [
    "Pastry",
    "Z_Scratch",
    "K_Scratch",
    "Stains",
    "Dirtiness",
    "Bumps",
    "Other_Faults",
]

TARGET_COLUMN_NAME = "fault_type"

# Plain-English descriptions for beginner-friendly documentation and UI tooltips.
FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "X_Minimum": "Minimum X-coordinate of the detected fault bounding box.",
    "X_Maximum": "Maximum X-coordinate of the detected fault bounding box.",
    "Y_Minimum": "Minimum Y-coordinate of the detected fault bounding box.",
    "Y_Maximum": "Maximum Y-coordinate of the detected fault bounding box.",
    "Pixels_Areas": "Number of pixels inside the detected fault area.",
    "X_Perimeter": "Perimeter length of the fault along the X-axis.",
    "Y_Perimeter": "Perimeter length of the fault along the Y-axis.",
    "Sum_of_Luminosity": "Total brightness (luminosity) summed across fault pixels.",
    "Minimum_of_Luminosity": "Lowest pixel luminosity inside the fault region.",
    "Maximum_of_Luminosity": "Highest pixel luminosity inside the fault region.",
    "Length_of_Conveyer": "Conveyer length scale associated with the inspected plate.",
    "TypeOfSteel_A300": "Binary indicator (1 if steel type A300, else 0).",
    "TypeOfSteel_A400": "Binary indicator (1 if steel type A400, else 0).",
    "Steel_Plate_Thickness": "Thickness measurement of the steel plate.",
    "Edges_Index": "Geometric index measuring fault proximity/behavior near edges.",
    "Empty_Index": "Index measuring empty/internal void ratio in the bounding box.",
    "Square_Index": "Index measuring how closely the fault shape resembles a square.",
    "Outside_X_Index": "Ratio describing fault extent relative to outer X dimension.",
    "Edges_X_Index": "Edge-structure index along the X-axis.",
    "Edges_Y_Index": "Edge-structure index along the Y-axis.",
    "Outside_Global_Index": "Global boundary spacing/orientation indicator.",
    "LogOfAreas": "Logarithm (base 10) transform of the fault pixel area.",
    "Log_X_Index": "Log-scale index of the fault X-axis extent.",
    "Log_Y_Index": "Log-scale index of the fault Y-axis extent.",
    "Orientation_Index": "Index describing the aspect/orientation of the defect.",
    "Luminosity_Index": "Relative brightness index compared to the plate surface.",
    "SigmoidOfAreas": "Sigmoid-transformed fault area metric.",
}


def ensure_directories() -> None:
    """Create required output directories if they do not already exist."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def download_raw_dataset(force: bool = False) -> pd.DataFrame:
    """Download the Steel Plates Faults dataset from UCI using ``ucimlrepo``.

    Preserves the exact original combined dataframe in ``data/raw/`` without
    modifying column names or values.
    """
    ensure_directories()

    if RAW_DATA_PATH.exists() and not force:
        logger.info("Loading existing raw dataset from %s", RAW_DATA_PATH)
        return pd.read_csv(RAW_DATA_PATH)

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise ImportError(
            "Package 'ucimlrepo' is required to download the dataset. "
            "Install dependencies via: pip install -r requirements.txt"
        ) from exc

    logger.info("Fetching UCI Steel Plates Faults dataset (id=%d)...", UCI_DATASET_ID)
    dataset = fetch_ucirepo(id=UCI_DATASET_ID)

    X_raw: pd.DataFrame = dataset.data.features.copy()
    y_raw: pd.DataFrame = dataset.data.targets.copy()

    # Combine features and one-hot targets into one untouched raw CSV.
    raw_df = pd.concat([X_raw, y_raw], axis=1)
    raw_df.to_csv(RAW_DATA_PATH, index=False)
    logger.info("Saved raw dataset (%d rows, %d cols) to %s", raw_df.shape[0], raw_df.shape[1], RAW_DATA_PATH)

    # Save UCI metadata for transparency and reproducibility.
    metadata_payload: Dict[str, Any] = {
        "uci_id": UCI_DATASET_ID,
        "name": getattr(dataset.metadata, "name", "Steel Plates Faults"),
        "repository_url": getattr(
            dataset.metadata,
            "repository_url",
            "https://archive.ics.uci.edu/dataset/198/steel+plates+faults",
        ),
        "num_instances": int(raw_df.shape[0]),
        "num_features": int(X_raw.shape[1]),
        "num_targets": int(y_raw.shape[1]),
        "feature_columns": list(X_raw.columns),
        "target_columns": list(y_raw.columns),
        "abstract": getattr(dataset.metadata, "abstract", ""),
        "creators": getattr(dataset.metadata, "creators", None),
        "year_of_dataset_creation": getattr(dataset.metadata, "year_of_dataset_creation", None),
        "has_missing_values": getattr(dataset.metadata, "has_missing_values", None),
    }
    RAW_METADATA_PATH.write_text(json.dumps(metadata_payload, indent=2, default=str), encoding="utf-8")
    logger.info("Saved dataset metadata to %s", RAW_METADATA_PATH)

    return raw_df


def load_raw_dataset() -> pd.DataFrame:
    """Load the raw dataset from disk, downloading it first if absent."""
    if not RAW_DATA_PATH.exists():
        return download_raw_dataset(force=False)
    return pd.read_csv(RAW_DATA_PATH)


def validate_raw_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Run comprehensive data-quality checks on the raw dataframe."""
    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    missing_targets = [col for col in TARGET_COLUMNS if col not in df.columns]
    extra_columns = [col for col in df.columns if col not in FEATURE_COLUMNS + TARGET_COLUMNS]

    missing_values_per_col = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    total_missing = int(df.isna().sum().sum())

    numeric_df = df.select_dtypes(include=[np.number])
    infinite_count = int(np.isinf(numeric_df.to_numpy(dtype=float)).sum()) if not numeric_df.empty else 0

    duplicate_rows = int(df.duplicated().sum())

    target_row_sum_issues = 0
    class_counts: Dict[str, int] = {}
    class_percentages: Dict[str, float] = {}
    if not missing_targets:
        target_sums = df[TARGET_COLUMNS].sum(axis=1)
        target_row_sum_issues = int((target_sums != 1).sum())
        for col in TARGET_COLUMNS:
            cnt = int((df[col] == 1).sum())
            class_counts[col] = cnt
            class_percentages[col] = round((cnt / len(df)) * 100, 2) if len(df) > 0 else 0.0

    steel_type_issues = 0
    if "TypeOfSteel_A300" in df.columns and "TypeOfSteel_A400" in df.columns:
        steel_sums = df["TypeOfSteel_A300"] + df["TypeOfSteel_A400"]
        steel_type_issues = int((steel_sums != 1).sum())

    x_bound_issues = 0
    if "X_Minimum" in df.columns and "X_Maximum" in df.columns:
        x_bound_issues = int((df["X_Maximum"] < df["X_Minimum"]).sum())

    y_bound_issues = 0
    if "Y_Minimum" in df.columns and "Y_Maximum" in df.columns:
        y_bound_issues = int((df["Y_Maximum"] < df["Y_Minimum"]).sum())

    min_nonzero = min((v for v in class_counts.values() if v > 0), default=0)

    report: Dict[str, Any] = {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "expected_feature_count": len(FEATURE_COLUMNS),
        "expected_target_count": len(TARGET_COLUMNS),
        "missing_feature_columns": missing_features,
        "missing_target_columns": missing_targets,
        "extra_columns": extra_columns,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "total_missing_values": total_missing,
        "missing_values_per_column": missing_values_per_col,
        "infinite_values_count": infinite_count,
        "duplicate_row_count": duplicate_rows,
        "target_row_sum_not_equal_to_1": target_row_sum_issues,
        "steel_type_indicator_issues": steel_type_issues,
        "x_max_lt_x_min_count": x_bound_issues,
        "y_max_lt_y_min_count": y_bound_issues,
        "class_counts": class_counts,
        "class_percentages": class_percentages,
        "imbalance_ratio_max_to_min": (
            round(max(class_counts.values()) / min_nonzero, 2)
            if class_counts and min_nonzero > 0
            else None
        ),
    }
    return report


def decode_target_column(df: pd.DataFrame, target_cols: List[str] = TARGET_COLUMNS) -> pd.Series:
    """Convert mutually exclusive one-hot target columns into a single label Series."""
    missing = [col for col in target_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing target columns required for decoding: {missing}")

    target_sums = df[target_cols].sum(axis=1)
    if (target_sums != 1).any():
        bad_count = int((target_sums != 1).sum())
        raise ValueError(
            f"Found {bad_count} rows where one-hot target columns do not sum to 1. "
            "Clean or inspect target encoding before decoding."
        )

    return df[target_cols].idxmax(axis=1).rename(TARGET_COLUMN_NAME)


def derive_steel_type(df: pd.DataFrame) -> pd.Series:
    """Derive a readable steel type column for EDA, SQL, and BI reporting only."""
    conditions = [
        (df["TypeOfSteel_A300"] == 1) & (df["TypeOfSteel_A400"] == 0),
        (df["TypeOfSteel_A400"] == 1) & (df["TypeOfSteel_A300"] == 0),
    ]
    choices = ["A300", "A400"]
    return pd.Series(np.select(conditions, choices, default="Unknown"), index=df.index, name="steel_type")


def clean_and_prepare_dataset(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate and clean raw steel plates faults data without mutating ``raw_df``."""
    validation = validate_raw_dataset(raw_df)

    if validation["missing_feature_columns"] or validation["missing_target_columns"]:
        raise ValueError(
            "Dataset schema mismatch. "
            f"Missing features: {validation['missing_feature_columns']}; "
            f"Missing targets: {validation['missing_target_columns']}"
        )

    df = raw_df[FEATURE_COLUMNS + TARGET_COLUMNS].copy()

    # Enforce numeric types cleanly.
    for col in FEATURE_COLUMNS + TARGET_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Replace infinite values with NaN so downstream imputers handle them safely.
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    rows_initial = len(df)

    # Remove rows with missing or invalid target encoding.
    df = df.dropna(subset=TARGET_COLUMNS).copy()
    valid_target_mask = df[TARGET_COLUMNS].sum(axis=1) == 1
    rows_invalid_targets = int((~valid_target_mask).sum())
    if rows_invalid_targets > 0:
        logger.warning("Dropping %d rows with invalid one-hot target sum != 1.", rows_invalid_targets)
        df = df.loc[valid_target_mask].copy()

    # Drop exact duplicates to prevent train-test leakage of identical records.
    rows_before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = rows_before_dedup - len(df)
    if duplicates_removed > 0:
        logger.warning("Removed %d exact duplicate rows.", duplicates_removed)

    # Decode target labels and add readable analytics metadata.
    df[TARGET_COLUMN_NAME] = decode_target_column(df, TARGET_COLUMNS)
    df["steel_type"] = derive_steel_type(df)
    df.insert(0, "sample_id", np.arange(1, len(df) + 1))

    # Cast one-hot target columns to int for clean CSV/SQL exports.
    for col in TARGET_COLUMNS:
        df[col] = df[col].astype(int)

    validation["cleaning_summary"] = {
        "rows_initial": int(rows_initial),
        "rows_invalid_targets_dropped": int(rows_invalid_targets),
        "exact_duplicates_removed": int(duplicates_removed),
        "rows_final": int(len(df)),
        "missing_feature_values_remaining": int(df[FEATURE_COLUMNS].isna().sum().sum()),
    }
    return df, validation


def get_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return strictly separated modeling inputs (27 features) and target series."""
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Processed dataframe is missing required feature columns: {missing}")

    X = df[FEATURE_COLUMNS].copy()
    if TARGET_COLUMN_NAME in df.columns:
        y = df[TARGET_COLUMN_NAME].copy()
    else:
        y = decode_target_column(df, TARGET_COLUMNS)
    return X, y


def load_processed_dataset() -> pd.DataFrame:
    """Load the processed CSV from ``data/processed/``, running preprocessing if needed."""
    if not PROCESSED_DATA_PATH.exists():
        df, _ = run_preprocessing()
        return df
    return pd.read_csv(PROCESSED_DATA_PATH)


def run_preprocessing(force_download: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute end-to-end download, validation, cleaning, and saving."""
    ensure_directories()
    raw_df = download_raw_dataset(force=force_download)
    processed_df, validation = clean_and_prepare_dataset(raw_df)

    processed_df.to_csv(PROCESSED_DATA_PATH, index=False)
    VALIDATION_REPORT_PATH.write_text(json.dumps(validation, indent=2), encoding="utf-8")

    logger.info(
        "Saved processed dataset (%d rows, %d cols) to %s",
        processed_df.shape[0],
        processed_df.shape[1],
        PROCESSED_DATA_PATH,
    )
    logger.info("Saved data validation summary to %s", VALIDATION_REPORT_PATH)
    return processed_df, validation


if __name__ == "__main__":
    processed, report = run_preprocessing()
    print("\n=== Data Validation Summary ===")
    print(f"Raw shape: {report['row_count']} rows x {report['column_count']} columns")
    print(f"Total missing values (raw): {report['total_missing_values']}")
    print(f"Duplicate rows (raw): {report['duplicate_row_count']}")
    print(f"Target encoding issues (sum != 1): {report['target_row_sum_not_equal_to_1']}")
    print(f"Class counts: {report['class_counts']}")
    print(f"Imbalance ratio (max/min): {report['imbalance_ratio_max_to_min']}")
    print(f"Final processed shape: {processed.shape[0]} rows x {processed.shape[1]} columns")
