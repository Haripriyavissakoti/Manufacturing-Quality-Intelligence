"""Automated tests for Manufacturing Quality Intelligence.

Unit tests use a small, clearly labeled synthetic fixture matching the 27-feature
and 7-target UCI Steel Plates Faults schema so tests run offline in milliseconds.
Integration checks against the downloaded UCI dataset run automatically whenever
``data/raw/steel_plates_faults_raw.csv`` is present.

Run from project root:
    pytest -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import (
    CONTINUOUS_ANOMALY_FEATURES,
    build_isolation_forest_pipeline,
    score_dataframe,
)
from src.predict import predict_batch, predict_single, validate_prediction_input
from src.preprocessing import (
    FEATURE_COLUMNS,
    RAW_DATA_PATH,
    TARGET_COLUMNS,
    TARGET_COLUMN_NAME,
    clean_and_prepare_dataset,
    decode_target_column,
    get_features_and_target,
    validate_raw_dataset,
)
from src.train_model import build_base_pipelines


def make_unit_test_fixture(n_rows: int = 35, seed: int = 123) -> pd.DataFrame:
    """Create a tiny clearly synthetic fixture ONLY for offline unit testing."""
    rng = np.random.default_rng(seed)
    data = {}
    for col in FEATURE_COLUMNS:
        if col in ("TypeOfSteel_A300", "TypeOfSteel_A400"):
            continue
        data[col] = rng.normal(loc=10.0, scale=2.0, size=n_rows)

    # Ensure valid coordinate ordering and binary steel type indicators.
    data["X_Minimum"] = rng.integers(0, 500, size=n_rows)
    data["X_Maximum"] = data["X_Minimum"] + rng.integers(5, 100, size=n_rows)
    data["Y_Minimum"] = rng.integers(0, 500, size=n_rows)
    data["Y_Maximum"] = data["Y_Minimum"] + rng.integers(5, 100, size=n_rows)
    steel_a300 = rng.integers(0, 2, size=n_rows)
    data["TypeOfSteel_A300"] = steel_a300
    data["TypeOfSteel_A400"] = 1 - steel_a300

    # Balanced one-hot targets across all 7 classes.
    targets = np.zeros((n_rows, len(TARGET_COLUMNS)), dtype=int)
    for idx in range(n_rows):
        targets[idx, idx % len(TARGET_COLUMNS)] = 1
    for t_idx, col in enumerate(TARGET_COLUMNS):
        data[col] = targets[:, t_idx]

    return pd.DataFrame(data)


def test_schema_constants_match_uci_spec() -> None:
    assert len(FEATURE_COLUMNS) == 27
    assert len(TARGET_COLUMNS) == 7
    assert "K_Scratch" in TARGET_COLUMNS


def test_clean_and_prepare_dataset_validates_and_decodes() -> None:
    raw = make_unit_test_fixture(n_rows=28)
    # Add one exact duplicate row to confirm deduplication works.
    raw_with_dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)

    cleaned, report = clean_and_prepare_dataset(raw_with_dup)
    assert report["duplicate_row_count"] == 1
    assert report["cleaning_summary"]["exact_duplicates_removed"] == 1
    assert len(cleaned) == 28
    assert TARGET_COLUMN_NAME in cleaned.columns
    assert set(cleaned[TARGET_COLUMN_NAME].unique()) == set(TARGET_COLUMNS)
    assert "steel_type" in cleaned.columns

    X, y = get_features_and_target(cleaned)
    assert X.shape == (28, 27)
    assert y.shape == (28,)
    assert TARGET_COLUMN_NAME not in X.columns
    assert "steel_type" not in X.columns


def test_decode_target_column_raises_on_invalid_onehot() -> None:
    bad_df = make_unit_test_fixture(n_rows=5)
    bad_df.loc[0, TARGET_COLUMNS[0]] = 0
    bad_df.loc[0, TARGET_COLUMNS[1]] = 0
    with pytest.raises(ValueError, match="do not sum to 1"):
        decode_target_column(bad_df, TARGET_COLUMNS)


def test_validate_prediction_input_catches_errors() -> None:
    valid_df = make_unit_test_fixture(n_rows=3)[FEATURE_COLUMNS]

    with pytest.raises(ValueError, match="empty"):
        validate_prediction_input(valid_df.iloc[0:0], FEATURE_COLUMNS)

    with pytest.raises(ValueError, match="missing"):
        validate_prediction_input(valid_df.drop(columns=["LogOfAreas"]), FEATURE_COLUMNS)

    bad_str = valid_df.copy()
    bad_str["LogOfAreas"] = "invalid_text"
    with pytest.raises(ValueError, match="Non-numeric"):
        validate_prediction_input(bad_str, FEATURE_COLUMNS)

    bad_inf = valid_df.copy()
    bad_inf.loc[0, "Edges_Index"] = np.inf
    with pytest.raises(ValueError, match="Infinite"):
        validate_prediction_input(bad_inf, FEATURE_COLUMNS)


def test_model_pipelines_fit_and_predict() -> None:
    raw = make_unit_test_fixture(n_rows=35)
    cleaned, _ = clean_and_prepare_dataset(raw)
    X, y = get_features_and_target(cleaned)

    pipelines = build_base_pipelines(random_state=42)
    assert set(pipelines.keys()) == {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    }

    rf = pipelines["Random Forest"]
    rf.fit(X, y)
    metadata = {"feature_columns": FEATURE_COLUMNS}

    batch_out = predict_batch(X.head(4), model=rf, metadata=metadata)
    assert len(batch_out) == 4
    assert "predicted_fault" in batch_out.columns
    assert "confidence" in batch_out.columns
    assert batch_out["confidence"].between(0.0, 1.0).all()

    single_out = predict_single(X.iloc[0].to_dict(), model=rf, metadata=metadata)
    assert single_out["predicted_fault"] in TARGET_COLUMNS
    assert abs(sum(single_out["probabilities"].values()) - 1.0) < 1e-2


def test_anomaly_detection_pipeline_scores_dataframe() -> None:
    raw = make_unit_test_fixture(n_rows=40)
    cleaned, _ = clean_and_prepare_dataset(raw)

    pipe = build_isolation_forest_pipeline(contamination=0.10, random_state=42)
    pipe.fit(cleaned[CONTINUOUS_ANOMALY_FEATURES])
    scored = score_dataframe(cleaned, pipe, CONTINUOUS_ANOMALY_FEATURES)

    assert len(scored) == len(cleaned)
    assert set(scored["anomaly_label"].unique()).issubset({"Normal", "Anomaly"})
    assert scored["is_anomaly"].isin([0, 1]).all()
    assert scored["anomaly_flag"].isin([-1, 1]).all()


def test_anomaly_pipeline_rejects_invalid_contamination() -> None:
    with pytest.raises(ValueError, match="Contamination"):
        build_isolation_forest_pipeline(contamination=0.0)


def test_streamlit_dashboard_imports_cleanly() -> None:
    import dashboard.app as app_module

    assert callable(app_module.main)


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="Raw UCI dataset not yet downloaded.")
def test_real_uci_dataset_structure() -> None:
    raw_df = pd.read_csv(RAW_DATA_PATH)
    report = validate_raw_dataset(raw_df)
    assert report["missing_feature_columns"] == []
    assert report["missing_target_columns"] == []
    assert report["expected_feature_count"] == 27
    assert report["expected_target_count"] == 7
    assert report["row_count"] > 1000
