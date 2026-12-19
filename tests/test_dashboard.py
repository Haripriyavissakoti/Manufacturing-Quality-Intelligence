"""Unit tests for SteelSight AI dashboard helper and view modules."""

from __future__ import annotations

import pandas as pd

from dashboard.data_loader import (
    ANOMALY_RESULTS_CSV,
    CONTINUOUS_ANOMALY_FEATURES,
    MODEL_METADATA_PATH,
    PROCESSED_DATA_PATH,
    check_batch_out_of_range,
    check_out_of_range_features,
    compute_record_deviation_profile,
    compute_strong_correlations,
    load_json_safe,
)
from src.preprocessing import FEATURE_COLUMNS


def test_dashboard_imports_all_workspaces() -> None:
    import dashboard.app as app_module
    from dashboard.views.anomaly_center import render_anomaly_center
    from dashboard.views.command_center import render_command_center
    from dashboard.views.defect_intelligence import render_defect_intelligence
    from dashboard.views.evaluation_lab import render_evaluation_lab
    from dashboard.views.workbench import render_classification_workbench

    assert callable(app_module.main)
    assert callable(render_command_center)
    assert callable(render_classification_workbench)
    assert callable(render_anomaly_center)
    assert callable(render_defect_intelligence)
    assert callable(render_evaluation_lab)


def test_feature_groups_cover_exact_27_features() -> None:
    from dashboard.views.workbench import FEATURE_GROUPS

    grouped = [feat for _, cols in FEATURE_GROUPS for feat in cols]
    assert len(grouped) == len(FEATURE_COLUMNS) == 27
    assert set(grouped) == set(FEATURE_COLUMNS)


def test_out_of_range_validators() -> None:
    metadata = {
        "feature_summary_stats": {
            "X_Minimum": {"min": 0.0, "max": 100.0},
            "LogOfAreas": {"min": 0.5, "max": 4.0},
        }
    }
    single_warns = check_out_of_range_features({"X_Minimum": -5.0, "LogOfAreas": 2.0}, metadata)
    assert len(single_warns) == 1
    assert single_warns[0]["Feature"] == "X_Minimum"

    batch_df = pd.DataFrame({"X_Minimum": [-1.0, 50.0, 120.0], "LogOfAreas": [1.0, 2.0, 3.0]})
    batch_warns = check_batch_out_of_range(batch_df, ["X_Minimum", "LogOfAreas"], metadata)
    assert len(batch_warns) == 1
    assert int(batch_warns.iloc[0]["Below Train Min"]) == 1
    assert int(batch_warns.iloc[0]["Above Train Max"]) == 1


def test_compute_strong_correlations_filters_threshold() -> None:
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "c": [4, 1, 3, 2]})
    strong = compute_strong_correlations(df.corr(), threshold=0.9)
    assert len(strong) == 1
    assert strong.iloc[0]["Feature A"] == "a"
    assert strong.iloc[0]["Feature B"] == "b"


def test_record_deviation_profile_uses_real_data_if_present() -> None:
    if not ANOMALY_RESULTS_CSV.exists():
        return
    anom_df = pd.read_csv(ANOMALY_RESULTS_CSV)
    profile = compute_record_deviation_profile(anom_df.iloc[0], anom_df, CONTINUOUS_ANOMALY_FEATURES)
    assert len(profile) == len(CONTINUOUS_ANOMALY_FEATURES)
    assert "z_vs_dataset" in profile.columns
    assert "z_vs_class" in profile.columns


def test_saved_artifacts_match_expected_schema_keys() -> None:
    if MODEL_METADATA_PATH.exists():
        meta = load_json_safe(MODEL_METADATA_PATH)
        assert meta is not None
        assert "best_model_name" in meta
        assert "feature_summary_stats" in meta
        assert len(meta["feature_summary_stats"]) == 27
    if PROCESSED_DATA_PATH.exists():
        df = pd.read_csv(PROCESSED_DATA_PATH)
        assert len(df) == 1941
